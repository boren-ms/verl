"""Score E8, paired bootstrap baselines, duration bins, and window diagnostics."""

import argparse
import bisect
import hashlib
import json
import math
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import blobfile as bf

from recipe.phimm.tools import longform_merge as lm

CORPORA = ("earnings21", "earnings22", "coraal")
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/outputs/v2611_eval"
SPECS = {
    "E4": ("longform-v2d-eurs-s1400-e4-h0-merge60s", 60, 512),
    "E7": ("longform-v2d-eurs-s1400-e7-h2-seg30", 30, 512),
    "E8-90": ("longform-v2d-eurs-s1400-e8-h0-merge90s", 90, 1024),
    "E8-120": ("longform-v2d-eurs-s1400-e8-h0-merge120s", 120, 1024),
    "E8-180": ("longform-v2d-eurs-s1400-e8-h0-merge180s", 180, 1536),
}
BIN_NAMES = ("<10 min", "10-30 min", "30-60 min", ">=60 min")


def repeated_fourgram(words):
    return any(
        words[index : index + 4] == words[index + 4 : index + 8] == words[index + 8 : index + 12]
        for index in range(len(words) - 11)
    )


def analyze_recording(task):
    from rapidfuzz.distance import Levenshtein

    from recipe.phimm.reward.asr_eval import _hf_english_normalizer as normalize

    name, corpus, parent, detail, row, duration, cap = task
    texts = lm.clean_segments(detail["segment_outputs"])
    reference = detail["reward_model"]["ground_truth"]
    score = lm.score(" ".join(texts), reference)
    counts = {key: int(score[key]) for key in ("n_err", "n_ref", "n_ins", "n_del", "n_sub")}
    assert counts["n_err"] == int(row["n_err"]), (name, corpus, parent, "n_err")
    assert counts["n_ref"] == int(row["n_ref"]), (name, corpus, parent, "n_ref")
    reference_words = normalize(reference).split()
    segment_words = [normalize(text).split() if text.strip() else [] for text in texts]
    hypothesis_words = [word for words in segment_words for word in words]
    mapping = lm.hyp_to_ref_map(reference_words, hypothesis_words)
    deleted = bytearray(len(reference_words))
    for tag, start, end, _, _ in Levenshtein.opcodes(reference_words, hypothesis_words):
        if tag == "delete":
            deleted[start:end] = bytes([1]) * (end - start)
    stats = Counter(segments=len(texts))
    maxima = {"max_prompt_tokens": 0, "max_response_tokens": 0, "max_window_seconds": 0.0}
    evidence = []
    offset = 0
    token_counts = detail.get("segment_token_counts")
    if token_counts is not None:
        assert len(token_counts) == len(texts)
    for index, words in enumerate(segment_words):
        start = mapping[offset]
        offset += len(words)
        end = mapping[offset]
        ref_size = end - start
        tail_size = max(5, math.ceil(ref_size * 0.2))
        eligible = ref_size >= 5
        tail_deletion = eligible and tail_size <= ref_size and all(deleted[end - tail_size : end])
        repeat = repeated_fourgram(words)
        empty = not texts[index].strip()
        raw_empty = not detail["segment_outputs"][index].strip()
        stats.update(
            {
                "tail_audit_eligible": eligible,
                "tail20_deleted": tail_deletion,
                "repeated_4gram_3x": repeat,
                "empty_clean_output": empty,
                "empty_raw_output": raw_empty,
            }
        )
        if token_counts is not None:
            count = token_counts[index]
            prompt_tokens, response_tokens = count["prompt_tokens"], count["response_tokens"]
            assert isinstance(prompt_tokens, int)
            stats.update(
                {
                    "exact_token_count_windows": 1,
                    "at_response_cap": response_tokens >= cap,
                    "at_prompt_cap": prompt_tokens >= 4096,
                    "over_prompt_cap": prompt_tokens > 4096,
                }
            )
            maxima["max_prompt_tokens"] = max(maxima["max_prompt_tokens"], prompt_tokens)
            maxima["max_response_tokens"] = max(maxima["max_response_tokens"], response_tokens)
        span = lm.seg_span(detail["asr_segments"][index])
        maxima["max_window_seconds"] = max(maxima["max_window_seconds"], span[1] - span[0])
        if tail_deletion or repeat or empty:
            evidence.append(
                {
                    "segment": index,
                    "span": span,
                    "tail20_deleted": bool(tail_deletion),
                    "repeat": repeat,
                    "empty": empty,
                    "aligned_ref_words": ref_size,
                    "tail_ref": " ".join(reference_words[max(start, end - tail_size) : end]),
                    "hyp_tail": " ".join(words[-40:]),
                }
            )
    return {
        "run": name,
        "corpus": corpus,
        "parent": parent,
        "duration_seconds": duration,
        "duration_bin": BIN_NAMES[bisect.bisect_right((600, 1800, 3600), duration)],
        "counts": counts,
        "audit": dict(stats),
        "maxima": maxima,
        "evidence": evidence,
    }


def summarize(records):
    totals = Counter(n_err=0, n_ref=0, n_ins=0, n_del=0, n_sub=0)
    for record in records:
        totals.update(record["counts"])
    return {**totals, "recordings": len(records), "wer": totals["n_err"] / max(totals["n_ref"], 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/root/longform/r4/analysis.json")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    data, hashes, durations = {}, {}, {}
    for name, (job, _, _) in SPECS.items():
        data[name] = {}
        for corpus in CORPORA:
            path = f"{OUTPUT_ROOT}/{job}/val_data_gen/{corpus}/0.jsonl"
            with bf.BlobFile(path, "r") as stream:
                rows = [json.loads(line) for line in stream]
            records = {}
            for row in rows:
                detail = json.loads(row["asr_detail"])
                parent = (detail.get("extra_info") or {}).get("parent_audio_path") or detail["audio_path"].split("#")[0]
                assert parent not in records
                records[parent] = (detail, row)
                if name == "E4":
                    durations[corpus, parent] = max(lm.seg_span(segment)[1] for segment in detail["asr_segments"])
            data[name][corpus] = records
            assert len(records) == {"earnings21": 44, "earnings22": 125, "coraal": 271}[corpus]
            refs = "".join(records[parent][0]["reward_model"]["ground_truth"] for parent in sorted(records))
            digest = hashlib.sha256(refs.encode()).hexdigest()
            hashes[name, corpus] = digest
            if name != "E4":
                assert set(records) == set(data["E4"][corpus])
                assert digest == hashes["E4", corpus]
            print("LOADED", name, corpus, len(records), flush=True)
    tasks = [
        (name, corpus, parent, detail, row, durations[corpus, parent], cap)
        for name, (_, _, cap) in SPECS.items()
        for corpus in CORPORA
        for parent, (detail, row) in data[name][corpus].items()
    ]
    records = []
    with Pool(args.workers) as pool:
        for record in pool.imap_unordered(analyze_recording, tasks, chunksize=1):
            records.append(record)
            if len(records) % 100 == 0:
                print("SCORED", len(records), "/", len(tasks), flush=True)
    result = {
        "runs": {},
        "bootstrap": {},
        "reference_sha256": {corpus: hashes["E4", corpus] for corpus in CORPORA},
        "scoring": "HF English normalizer; kaldialign merge_compounds=True; exact stored-score assertions",
        "tail_deletion_method": (
            "Proxy: whole-recording ordinary-word Levenshtein alignment; boundaries at next window first "
            "hypothesis word; last >=20% and >=5 aligned reference words all deleted. "
            "Not timestamp-grounded; empty/no-reference windows are ineligible."
        ),
        "duration_method": (
            "Maximum canonical E4 segment end, including leading and internal gaps; "
            "trailing audio outside the last annotated segment is unavailable."
        ),
        "no_repeat_ngram_block_count": None,
        "no_repeat_ngram_note": (
            "The vLLM logits processor does not expose a per-request block counter; unavailable, not zero."
        ),
    }
    indexed = {(record["run"], record["corpus"], record["parent"]): record for record in records}
    for name in SPECS:
        selected = [record for record in records if record["run"] == name]
        summary = {
            corpus: summarize([record for record in selected if record["corpus"] == corpus]) for corpus in CORPORA
        }
        summary["mean_wer"] = sum(summary[corpus]["wer"] for corpus in CORPORA) / 3
        summary["pooled"] = summarize(selected)
        summary["duration_bins"] = {
            scope: {
                bucket: summarize(
                    [
                        record
                        for record in selected
                        if (scope == "all" or record["corpus"] == scope) and record["duration_bin"] == bucket
                    ]
                )
                for bucket in BIN_NAMES
            }
            for scope in (*CORPORA, "all")
        }
        summary["failure_audit"] = {}
        for scope in (*CORPORA, "all"):
            subset = [record for record in selected if scope == "all" or record["corpus"] == scope]
            audit = Counter()
            for record in subset:
                audit.update(record["audit"])
            maxima = {key: max(record["maxima"][key] for record in subset) for key in subset[0]["maxima"]}
            summary["failure_audit"][scope] = {**audit, **maxima}
        result["runs"][name] = summary
    for name in ("E8-90", "E8-120", "E8-180"):
        result["bootstrap"][name] = {}
        for baseline in ("E4", "E7"):
            grouped = {}
            for corpus in CORPORA:
                parents = sorted(data[baseline][corpus])
                grouped[corpus] = (
                    [indexed[name, corpus, parent]["counts"]["n_err"] for parent in parents],
                    [indexed[baseline, corpus, parent]["counts"]["n_err"] for parent in parents],
                    [indexed[baseline, corpus, parent]["counts"]["n_ref"] for parent in parents],
                )
            result["bootstrap"][name][baseline] = lm.paired_bootstrap(grouped, reps=2000, seed=0)
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2))
    out.with_name("recordings.json").write_text(
        json.dumps(sorted(records, key=lambda row: (row["run"], row["corpus"], row["parent"])), indent=2)
    )
    print(json.dumps({name: row["mean_wer"] for name, row in result["runs"].items()}), flush=True)


if __name__ == "__main__":
    main()
