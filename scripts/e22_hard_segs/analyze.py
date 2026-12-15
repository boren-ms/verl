import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf
import numpy as np
from transformers import AutoTokenizer

from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.reward.asr_response import get_hyp_text


def rows(path):
    with bf.BlobFile(str(path), "rb") as raw:
        stream = gzip.GzipFile(fileobj=raw) if str(path).endswith(".gz") else raw
        for line in stream:
            if line.strip():
                yield json.loads(line)


def identities(row):
    result = set()
    for key in ("id", "UUID", "audio_path", "parent_audio_path", "WavPath", "recording_id", "session_id", "event_id"):
        value = row.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str | int):
                result.add(str(item).split("#", 1)[0].split("!", 1)[0])
    return result


def distribution(values):
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        **dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "p95", "max"),
                   np.quantile(values, [0, .1, .25, .5, .75, .9, .95, 1]).tolist(), strict=True)),
    }


def select(records):
    chosen = []
    seconds = 0.0
    session_seconds = Counter()
    rejected = Counter()
    for record in sorted(records, key=lambda item: (-item["variance"], -item["mean"], item["id"])):
        if not record["eligible"]:
            continue
        duration = record["duration"]
        session = record["session_id"]
        if session_seconds[session] + duration > 1800:
            rejected["session_cap"] += 1
        elif seconds + duration > 18000:
            rejected["duration_cap"] += 1
        else:
            chosen.append(record)
            seconds += duration
            session_seconds[session] += duration
    return chosen, dict(rejected)


def analyze(candidates, generations, tokenizer, reference_ids):
    groups = defaultdict(list)
    unknown = Counter()
    forbidden_sessions = {
        (candidate["source"], candidate["session_id"])
        for candidate in candidates.values() if identities(candidate) & reference_ids
    }
    for generation in generations:
        segment = generation.get("segment_id")
        if segment not in candidates:
            unknown[str(segment)] += 1
        else:
            groups[segment].append(generation)
    if unknown:
        raise ValueError(f"Unknown generation IDs: {dict(unknown)}")
    records = []
    for segment, candidate in candidates.items():
        outputs = groups[segment]
        reasons = []
        if (candidate["source"], candidate["session_id"]) in forbidden_sessions:
            reasons.append("direct_test_identity_overlap")
        if len(outputs) != 16 or len({output["uid"] for output in outputs}) != 16:
            reasons.append("incomplete_or_duplicate_rollouts")
        errors = []
        token_lengths = []
        empty_count = 0
        for output in outputs:
            detail = json.loads(output["asr_detail"])
            raw = detail["segment_outputs"]
            if len(raw) != 1:
                reasons.append("not_single_segment")
            hypothesis = get_hyp_text(raw, version=2609)
            result = measure_openasr_en_wer(hypothesis, candidate["text"])
            if result["n_ref"] == 0:
                reasons.append("empty_normalized_reference")
            if result["n_err"] != output["n_err"] or result["n_ref"] != output["n_ref"]:
                reasons.append("score_mismatch")
            if not math.isclose(result["wer"], output["wer"], abs_tol=1e-8):
                reasons.append("score_mismatch")
            errors.append(result["wer"])
            empty_count += not bool(result["normalized_hyp"])
            token_lengths.extend(len(tokenizer.encode(text, add_special_tokens=False)) for text in raw)
        if token_lengths and max(token_lengths) >= 752:
            reasons.append("suspected_response_limit")
        mean = statistics.mean(errors) if errors else None
        variance = statistics.variance(errors) if len(errors) >= 2 else None
        std = math.sqrt(variance) if variance is not None else None
        valid = not reasons
        eligible = valid and .05 <= mean <= .40 and std >= .02
        records.append({
            "id": segment,
            "source": candidate["source"],
            "session_id": candidate["session_id"],
            "duration": candidate["audio_length"],
            "rollouts": len(outputs),
            "mean": mean,
            "variance": variance,
            "std": std,
            "max_response_tokens": max(token_lengths, default=0),
            "empty_outputs": empty_count,
            "valid": valid,
            "eligible": eligible,
            "reasons": sorted(set(reasons)),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--generations", nargs="+", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish")
    parser.add_argument("--preparation", required=True)
    args = parser.parse_args()
    candidates = {}
    for path in args.candidates:
        for row in rows(path):
            if row["id"] in candidates:
                raise ValueError(f"Duplicate candidate: {row['id']}")
            candidates[row["id"]] = row
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
    with bf.BlobFile(args.preparation, "r") as stream:
        preparation = json.load(stream)
    reference_ids = set()
    for path in preparation["reference_manifests"]:
        for row in rows(path):
            reference_ids.update(identities(row))
    generations = (row for path in args.generations for row in rows(path))
    records = analyze(candidates, generations, tokenizer, reference_ids)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "rules": {"rollouts": 16, "mean_range": [.05, .40], "min_std": .02,
                  "variance_ddof": 1, "max_hours_per_source": 5, "max_seconds_per_session": 1800},
        "truncation_audit": "未持久化 finish_reason；逐原始响应重分词，>=752/768 token 保守排除疑似截断，不能证明其余输出无服务端截断。",
        "sources": {},
        "reference_identity_count": len(reference_ids),
    }
    with (output / "segment_statistics.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    for source in sorted({record["source"] for record in records}):
        subset = [record for record in records if record["source"] == source]
        valid = [record for record in subset if record["valid"]]
        chosen, cap_rejected = select(valid)
        selected_ids = {record["id"] for record in chosen}
        manifest = output / (source + "_selected.jsonl")
        manifest.write_text("".join(json.dumps(candidates[segment], ensure_ascii=False) + "\n"
                                    for segment in sorted(selected_ids)))
        audit = {
            "candidate_count": len(subset),
            "candidate_hours": sum(record["duration"] for record in subset) / 3600,
            "valid_count": len(valid),
            "eligible_count": sum(record["eligible"] for record in valid),
            "selected_count": len(chosen),
            "selected_hours": sum(record["duration"] for record in chosen) / 3600,
            "selected_sessions": len({record["session_id"] for record in chosen}),
            "exclusion_reasons": dict(Counter(reason for record in subset for reason in record["reasons"])),
            "selection_cap_rejections": cap_rejected,
            "empty_outputs": sum(record["empty_outputs"] for record in subset),
            "manifest": args.publish.rstrip("/") + "/" + manifest.name if args.publish else str(manifest),
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        for label, population in (("candidate_valid", valid), ("selected", chosen)):
            audit[label + "_distributions"] = {
                metric: distribution([record[metric] for record in population])
                for metric in ("mean", "variance", "std", "max_response_tokens")
            }
        summary["sources"][source] = audit
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (output / "segment_statistics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ["id"])
        writer.writeheader()
        writer.writerows(records)
    if args.publish:
        for path in output.iterdir():
            if path.is_file():
                with bf.BlobFile(args.publish.rstrip("/") + "/" + path.name, "wb") as stream:
                    stream.write(path.read_bytes())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
