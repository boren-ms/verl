# Copyright 2027 Bo Ren
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only preparation for the D4 paired SFT experiment; never runs inference."""

import argparse
import copy
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from recipe.phimm.data.prompts import get_task_output, get_task_prompt
from recipe.phimm.tools.spgi_d4_clean import clean_v4, extract_word_tokens

D2400 = (
    "az://orngwus2cresco/data/boren/outputs/v2611/"
    "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/"
)
SOURCES = (
    "earnings_org",
    "earnings_sc23",
    "quartr_b2_1st74_org",
    "quartr_b2_1st74_sc23",
    "fisher_org",
    "fisher_sc23",
)
CONFIG = Path(__file__).resolve().parents[1] / "config"
STYLES = ("display", "verb")
SEED = 42


def canonical_paths(row):
    """Use underlying files, ignoring chunk ranges, for conservative leakage exclusion."""
    paths = row.get("audio_path") or row.get("url")
    paths = paths if isinstance(paths, list) else [paths]
    if not paths or any(not isinstance(path, str) or not path for path in paths):
        raise ValueError("Missing or unsupported audio_path")
    return {path.split("#", 1)[0] for path in paths}


def audio_ids(row):
    """Include raw and formatted IDs so eval manifests can use either schema."""
    info = row.get("extra_info") or {}
    return {str(value) for value in (row.get("id"), row.get("audio_id"), info.get("id")) if value is not None}


def single_audio(row):
    """Collapse only verified contiguous whole-clip SC23 partitions into one request."""
    paths = row["audio_path"]
    paths = paths if isinstance(paths, list) else [paths]
    if len(canonical_paths(row)) != 1:
        raise ValueError("Not a single underlying audio")
    if len(paths) == 1:
        return paths[0]
    bounds, inner_sources = [], set()
    for path in paths:
        match = re.fullmatch(r"(.+)#([\d.]+)%:([\d.]+)%", path)
        if not match:
            raise ValueError("Unsupported SC23 partition")
        inner_sources.add(match[1])
        bounds.append((float(match[2]), float(match[3])))
    if len(inner_sources) != 1:
        raise ValueError("SC23 partitions must share the same inner audio source")
    if (
        bounds[0][0] != 0
        or bounds[-1][1] != 100
        or any(a >= b or (index and abs(a - bounds[index - 1][1]) > 1e-8) for index, (a, b) in enumerate(bounds))
    ):
        raise ValueError("SC23 does not partition the whole clip")
    # Keep inner time ranges; the recording-level canonical_paths key is only for deduplication.
    return inner_sources.pop()


def sample_candidates(sources, evaluation, *, count=3000, seed=SEED, max_duration=30.0):
    """Deterministic equal quotas, global org/SC23 dedup, and conservative eval exclusion."""
    if set(sources) != set(SOURCES) or count < 1280 or count % len(SOURCES):
        raise ValueError("Use all six sources and equal quotas (count >=1280 and divisible by 6)")
    if not 0 < max_duration <= 30:
        raise ValueError("Duration limit must be positive and no greater than 30 seconds")
    excluded_paths, excluded_ids = set(), set()
    for row in evaluation:
        excluded_paths.update(canonical_paths(row))
        excluded_ids.update(audio_ids(row))
    pools, rejected = {}, Counter()
    for source in SOURCES:
        eligible = []
        for row in sources[source]:
            try:
                duration = float(row["audio_length"])
                if not math.isfinite(duration) or not 0 < duration <= max_duration:
                    raise ValueError("duration")
                path = single_audio(row)
                if canonical_paths(row) & excluded_paths or audio_ids(row) & excluded_ids:
                    rejected["eval_overlap"] += 1
                    continue
                if not isinstance(row.get("text"), str) or not row["text"].strip() or not audio_ids(row):
                    raise ValueError("Missing reference or ID")
                eligible.append(
                    {
                        "audio_id": str(row["id"]),
                        "audio_path": path,
                        "source": source,
                        "duration": duration,
                        "reference": row["text"],
                        "original_audio_path": row["audio_path"],
                    }
                )
            except (ValueError, KeyError, TypeError):
                rejected["ineligible"] += 1
        # Stable under input traversal changes; a separate RNG per source avoids cross-source coupling.
        eligible.sort(key=lambda row: (row["audio_id"], row["audio_path"]))
        random.Random(f"{seed}:{source}").shuffle(eligible)
        pools[source] = iter(eligible)
    selected, used_paths, used_ids = [], set(), set()
    for _ in range(count // len(SOURCES)):
        for source in SOURCES:
            for row in pools[source]:
                paths = canonical_paths(row)
                if paths & used_paths or row["audio_id"] in used_ids:
                    rejected["duplicate_audio"] += 1
                    continue
                selected.append(row)
                used_paths.update(paths)
                used_ids.add(row["audio_id"])
                break
            else:
                raise ValueError(f"Insufficient unique short audio for balanced quota: {source}")
    return selected, dict(rejected)


def inference_tasks(candidates):
    """Create the existing batch_infer_score parquet contract with original task prompts."""
    return [
        {
            "audio_path": row["audio_path"],
            "source": row["source"],
            "audio_id": row["audio_id"],
            "duration": row["duration"],
            "style": style,
            "prompt": [{"role": "user", "content": get_task_prompt(style, "English", lang_hint=True)}],
            "data_source": f"d4_{style}",
            "reward_model": {"ground_truth": row["reference"], "gt_output": row["reference"]},
            # No parent_audio_path: batch_infer_score must keep these independent singleton tasks.
            "extra_info": {"id": f"{row['audio_id']}:{style}", "language": "English"},
        }
        for row in candidates
        for style in STYLES
    ]


def response_body(raw, style):
    """Reject wrong/multiple structure headers, empty responses, and obvious generation loops."""
    header = get_task_output(style, "English", text="")
    if not isinstance(raw, str) or not raw.startswith(header):
        raise ValueError("Invalid greedy header")
    body = raw[len(header) :]
    words = body.split()
    if not words or len(words) > 1600 or "<" in body or ">" in body:
        raise ValueError("Empty, structured, or excessive greedy body")
    for width in range(1, 9):
        for offset in range(len(words) - width * 8 + 1):
            unit = words[offset : offset + width]
            if words[offset : offset + width * 8] == unit * 8:
                raise ValueError("Greedy loop")
    return header, body


def index_generations(tasks, generations):
    """Bind every raw result to its exact singleton task; never use scoring-cleaned text."""
    indexed = {}
    for result in generations:
        index = result.get("sample_id")
        if type(index) is not int or index in indexed or not 0 <= index < len(tasks):
            raise ValueError("Duplicate or unknown generation sample_id")
        task = tasks[index]
        if any(result.get(key) != task[key] for key in ("audio_path", "data_source")) or (
            result.get("source_id") != task["extra_info"]["id"]
        ):
            raise ValueError("Generation/task identity mismatch")
        indexed[index] = result
    if set(indexed) != set(range(len(tasks))):
        raise ValueError("Incomplete paired greedy results")
    return indexed


def build_pairs(candidates, generations, validate, *, seed=SEED):
    """Build 20 paired batches, validating original and cleaned targets using real SFT encoding."""
    tasks = inference_tasks(candidates)
    indexed = index_generations(tasks, generations)
    buckets, rejected = {True: [], False: []}, Counter()
    for index, candidate in enumerate(candidates):
        pair = []
        try:
            for offset, style in enumerate(STYLES):
                result, task = indexed[index * 2 + offset], tasks[index * 2 + offset]
                if result.get("finish_reasons") != ["stop"]:
                    raise ValueError("Greedy did not finish normally")
                header, body = response_body(result.get("raw"), style)
                row = {
                    **copy.deepcopy(task),
                    "style": style,
                    "audio_id": candidate["audio_id"],
                    "source": candidate["source"],
                    "duration": candidate["duration"],
                }
                row["reward_model"]["gt_output"] = result["raw"]
                validate(row)
                pair.append(row)
                if style == "display":
                    cleaned, guard, _ = clean_v4(body)
                    removed = len(extract_word_tokens(body)) - len(extract_word_tokens(cleaned))
                    triggered = not guard and removed > 0 and bool(cleaned.strip()) and cleaned != body
                    # Guard failures or surface-only rewrites are not untriggered controls.
                    if guard or (cleaned != body and not triggered):
                        raise ValueError("Cleaner guard or non-deletion rewrite")
                    clean_target = header + cleaned if triggered else result["raw"]
            treatment = copy.deepcopy(pair)
            treatment[0]["reward_model"]["gt_output"] = clean_target
            validate(treatment[0])
            for row in [*pair, *treatment]:
                row["triggered"] = triggered
                row["removed_words"] = removed if triggered else 0
            buckets[triggered].append((pair, treatment))
        except ValueError as error:
            rejected[str(error)] += 1
    for triggered, required in ((True, 960), (False, 320)):
        if len(buckets[triggered]) < required:
            raise ValueError(
                f"Insufficient triggered={triggered}: {len(buckets[triggered])} < {required}; {rejected}。"
                "请增加 candidates --count（六源等额，须为 6 的倍数）并重新运行 greedy；不要放宽 guard 或重复补样。"
            )
        random.Random(f"{seed}:{triggered}").shuffle(buckets[triggered])
    s0, s1 = [], []
    for batch in range(20):
        pairs = buckets[True][batch * 48 : (batch + 1) * 48] + buckets[False][batch * 16 : (batch + 1) * 16]
        random.Random(seed + batch).shuffle(pairs)
        for control, treatment in pairs:
            s0.extend(control)
            s1.extend(treatment)
    validate_pairs(s0, s1)
    selected = s0[::2]
    return (
        s0,
        s1,
        {
            "eligible": {str(k): len(v) for k, v in buckets.items()},
            "rejected": dict(rejected),
            "selected_by_source": dict(Counter(row["source"] for row in selected)),
            "triggered_by_source": dict(Counter(row["source"] for row in selected if row["triggered"])),
            "untriggered_by_source": dict(Counter(row["source"] for row in selected if not row["triggered"])),
            "removed_words": sum(row["removed_words"] for row in selected),
            "batches": [{"index": i, "rows": 128, "audio": 64, "triggered": 48, "untriggered": 16} for i in range(20)],
        },
    )


def validate_pairs(s0, s1):
    """Fail closed unless the complete experiment has the single allowed treatment difference."""
    if len(s0) != 2560 or len(s1) != 2560:
        raise ValueError("Expected exactly 2560 rows per arm")
    seen_paths, seen_ids, changed = set(), set(), 0
    for batch in range(20):
        triggered_count = 0
        for offset in range(batch * 128, (batch + 1) * 128, 2):
            display, verb = s0[offset : offset + 2]
            paths = canonical_paths(display)
            if paths & seen_paths or display["audio_id"] in seen_ids:
                raise ValueError("Audio reused across paired rows")
            seen_paths.update(paths)
            seen_ids.add(display["audio_id"])
            if (display["style"], verb["style"]) != STYLES or any(
                display[key] != verb[key] for key in ("audio_path", "audio_id", "triggered")
            ):
                raise ValueError("Broken adjacent display/verb pair")
            triggered_count += display["triggered"]
            for index in (offset, offset + 1):
                before, after = s0[index], copy.deepcopy(s1[index])
                different = before["reward_model"]["gt_output"] != after["reward_model"]["gt_output"]
                expected = before["style"] == "display" and before["triggered"]
                if different != expected:
                    raise ValueError("Unexpected treatment target difference")
                if expected:
                    header, body = response_body(before["reward_model"]["gt_output"], "display")
                    if after["reward_model"]["gt_output"] != header + clean_v4(body)[0]:
                        raise ValueError("Treatment is not production clean_v4")
                after["reward_model"]["gt_output"] = before["reward_model"]["gt_output"]
                if before != after:
                    raise ValueError("Treatment changed metadata or prompt")
                changed += different
        if triggered_count != 48:
            raise ValueError("Every batch requires 48 triggered and 16 untriggered audio")
    if changed != 960:
        raise ValueError("Expected exactly 960 changed display targets")


def read_jsonl(path, digests):
    """Stream local or remote input without downloading manifests to this checkout."""
    import blobfile as bf

    digest = hashlib.sha256()
    with bf.BlobFile(str(path), "rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    digests[str(path)] = digest.hexdigest()


def write_jsonl(path, rows):
    """Write stable UTF-8 bytes for reproducible arm and provenance comparisons."""
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def verify_candidates(directory):
    """Require the candidate-stage checksums and immutable sampling contract before pairing."""
    stats = json.loads((directory / "statistics.json").read_text())
    if stats.get("stage") != "candidates" or not stats.get("eval_manifests") or stats["max_duration"] > 30:
        raise ValueError("Missing candidate/eval provenance")
    for name in ("candidates.jsonl", "tasks.parquet"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != stats["output_sha256"][name]:
            raise ValueError(f"Candidate checksum mismatch: {name}")
    return stats


def sft_validator(model, *, config=None, tokenizer=None, processor=None):
    """Use the real dataset's audio, chat-prefix, assistant-mask and 8192-token checks on CPU."""
    from omegaconf import OmegaConf

    from recipe.phimm.sft.dataset import ASRSFTDataset
    from recipe.phimm.utils.audio import set_chunk_load_mode

    if tokenizer is None or processor is None:
        import hf_qwen35_audio  # noqa: F401
        from transformers import AutoProcessor, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model)
        processor = AutoProcessor.from_pretrained(model)
    dataset = ASRSFTDataset.__new__(ASRSFTDataset)
    dataset.tokenizer, dataset.processor, dataset.is_train = tokenizer, processor, True
    dataset.config = config or OmegaConf.create(
        {
            "prompt_key": "prompt",
            "max_audio_dur": 30,
            "val_max_audio_dur": None,
            "max_length": 8192,
            "apply_chat_template_kwargs": {},
        }
    )
    set_chunk_load_mode(dataset.config.get("chunk_load_mode") or "indexed")

    def validate(row):
        dataset._encode(0, *dataset._load(0, dict(row)))

    return validate


def verify_inference_manifest(directory, tasks_path, *, seed=SEED):
    """Verify model, greedy settings and actual parquet digest using the existing batch tool."""
    from omegaconf import OmegaConf

    from recipe.phimm.tools.batch_infer_score import input_digest, load_rows

    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = OmegaConf.create(manifest["config"])
    rollout = cfg.actor_rollout_ref.rollout
    if (
        cfg.actor_rollout_ref.model.path.rstrip("/") != D2400.rstrip("/")
        or cfg.actor_rollout_ref.model.lora_rank != 0
        or rollout.n != 1
        or rollout.val_kwargs.temperature != 0
        or rollout.val_kwargs.top_p != 1
        or rollout.val_kwargs.top_k != -1
        or rollout.seed != seed
        or manifest.get("dirty") is not False
        or not re.fullmatch(r"[a-f0-9]{40}", manifest.get("commit", ""))
    ):
        raise ValueError("Expected clean D_2400 merged-HF greedy inference provenance")
    files = cfg.batch.parquet_files
    files = [files] if isinstance(files, str) else list(files or [])
    if files != [str(tasks_path)] or cfg.batch.dataset_yaml is not None or cfg.batch.limit != -1:
        raise ValueError("Inference must use the exact candidate tasks.parquet without a limit or YAML transforms")
    cfg.batch.parquet_files = [str(tasks_path)]
    cfg.batch.dataset_yaml = None
    rows = load_rows(cfg)
    if len(rows) != manifest["dataset_size"] or input_digest(rows) != manifest["data_sha256"]:
        raise ValueError("Inference input digest mismatch")
    return manifest


def main(argv=None):
    """Prepare candidates or paired targets, writing exclusively to a new local directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    candidates = sub.add_parser("candidates")
    candidates.add_argument("--eval-manifest", action="append", required=True)
    candidates.add_argument("--count", type=int, default=3000)
    candidates.add_argument("--max-duration", type=float, default=30)
    paired = sub.add_parser("paired")
    paired.add_argument("--candidates-dir", type=Path, required=True)
    paired.add_argument("--inference-dir", type=Path, required=True)
    paired.add_argument("--processor-path", required=True, help="Local cached D_2400 HF processor/tokenizer")
    for command in (candidates, paired):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if ":" in str(args.output_dir):
        parser.error("Outputs must be local; publication belongs to ExpManager")
    digests, stats = {}, {"seed": args.seed, "stage": args.stage}
    # Refuse reuse, including partial directories: no silent overwrite or mixed provenance.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.stage == "candidates":
        from itertools import chain

        from datasets import Dataset
        from omegaconf import OmegaConf

        sources = {}
        for source in SOURCES:
            conf = OmegaConf.load(CONFIG / f"data/train_data/offline_audio/split/{source}.yaml")[0]
            sources[source] = read_jsonl(conf.jsonl_paths, digests)
        evaluation = chain.from_iterable(read_jsonl(path, digests) for path in args.eval_manifest)
        rows, stats["rejected"] = sample_candidates(
            sources,
            evaluation,
            count=args.count,
            seed=args.seed,
            max_duration=args.max_duration,
        )
        write_jsonl(args.output_dir / "candidates.jsonl", rows)
        Dataset.from_list(inference_tasks(rows)).to_parquet(str(args.output_dir / "tasks.parquet"))
        stats.update(
            audio=len(rows),
            source_quotas=dict(Counter(row["source"] for row in rows)),
            max_duration=args.max_duration,
            eval_manifests=args.eval_manifest,
        )
    else:
        candidate_stats = verify_candidates(args.candidates_dir)
        if candidate_stats["seed"] != args.seed:
            raise ValueError("Candidate/pairing seeds differ")
        rows = list(read_jsonl(args.candidates_dir / "candidates.jsonl", digests))
        tasks = inference_tasks(rows)
        from datasets import Dataset

        actual = Dataset.from_parquet(str(args.candidates_dir / "tasks.parquet")).to_list()
        if actual != tasks:
            raise ValueError("Candidate/task mismatch")
        provenance = verify_inference_manifest(
            args.inference_dir, args.candidates_dir / "tasks.parquet", seed=args.seed
        )
        results = []
        from recipe.phimm.tools.batch_infer_score import OutputStore, complete_shard, shard_ranges

        for shard, (start, end) in enumerate(shard_ranges(len(tasks), provenance["config"]["batch"]["shard_size"])):
            path = args.inference_dir / "generations" / f"part-{shard:06d}.jsonl"
            marker = json.loads(path.with_suffix(".complete.json").read_text())
            if not complete_shard(path, start, end) or marker != OutputStore.record(None, path, start, end):
                raise ValueError(f"Invalid or uncommitted inference shard: {path}")
            results.extend(read_jsonl(path, digests))
        s0, s1, detail = build_pairs(rows, results, sft_validator(args.processor_path), seed=args.seed)
        for arm, manifest in (("s0", s0), ("s1", s1)):
            write_jsonl(args.output_dir / f"{arm}.jsonl", manifest)
        stats.update(detail)
        stats.update(
            audio=1280,
            rows_per_arm=2560,
            changed_targets=960,
            unchanged_rows=1600,
            inference=provenance,
            candidates=candidate_stats,
            processor_path=args.processor_path,
        )
        for path in (
            args.candidates_dir / "tasks.parquet",
            args.candidates_dir / "statistics.json",
            args.inference_dir / "manifest.json",
        ):
            digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        stats["processor_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(args.processor_path).iterdir())
            if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model")
        }
    stats["input_sha256"] = digests
    stats["output_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.output_dir.iterdir())
        if path.is_file()
    }
    (args.output_dir / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    (args.output_dir / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in sorted(args.output_dir.iterdir())
            if path.is_file()
        )
    )


if __name__ == "__main__":
    main()
