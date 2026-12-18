"""Score frozen M3b outputs with old/new references; never launch decoding or training."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import blobfile as bf
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.memory import replay_windows
from vibevoice_asr.moss.rl_data import open_text, read_jsonl
from vibevoice_asr.moss.rl_score import RewardConfig, WindowOutput, reference_items, score_span, score_trajectory
from vibevoice_asr.moss.rl_traj import window_validity


def shifted_items(items, offset):
    return [(item[0] + offset, item[1] + offset, *item[2:]) for item in items]


def quantized_turns(turns, lo, hi):
    result = []
    for start, end, speaker in turns:
        quantized_start = float(f"{start:.3f}")
        quantized_end = quantized_start + float(f"{end - start:.3f}")
        if quantized_end > lo - 1 and quantized_start < hi + 1:
            result.append((round(max(quantized_start, lo - 1), 3), round(min(quantized_end, hi + 1), 3), speaker))
    return result


def full_turns(words, gap, inclusive):
    result = []
    for speaker in sorted({item[2] for item in words}):
        current = None
        for start, end, _, _ in sorted((item for item in words if item[2] == speaker), key=lambda item: item[:2]):
            distance = start - current[1] if current else None
            merge = current is not None and (distance <= gap if inclusive else distance < gap)
            if merge and (inclusive or gap > 0):
                current[1] = max(current[1], end)
            else:
                if current is not None:
                    result.append(tuple(current))
                current = [start, end, speaker]
        if current is not None:
            result.append(tuple(current))
    return sorted(result)


def load_legacy(path):
    name = "vibevoice_asr.moss._legacy_rl_score"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--legacy-code", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--limit-per-source", type=int, default=0)
    parser.add_argument("--source", choices=("ami_train", "alimeeting_train", "aishell4_train"))
    parser.add_argument("--sessions", help="Enable diagnostic variants using the export's full-session catalog")
    parser.add_argument("--tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    root = args.root.rstrip("/")
    legacy = load_legacy(args.legacy_code)
    groups, new_rows = defaultdict(list), {}
    for row in read_jsonl(root + "/p3v3/traj/p3v3_train.jsonl"):
        if args.source and row["data_source"] != args.source:
            continue
        row.pop("state", None)
        groups[(row["data_source"], row["session"])].append(row)
    for row in read_jsonl(args.v2):
        new_rows[row["id"]] = row
    sessions = {(row["source"], row["session"]): row for row in read_jsonl(args.sessions)} if args.sessions else {}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(lambda: defaultdict(float))
    mismatches = defaultdict(int)
    maximum = defaultdict(float)
    examples, trajectories, windows, invalid = [], 0, 0, 0
    frozen_hash = hashlib.sha256()
    loaded_source, source_outputs = None, {}
    source_trajectories = defaultdict(int)
    diagnostic_mismatches = defaultdict(lambda: defaultdict(int))
    default, main_config = RewardConfig(), RewardConfig(der_collar=0.0, der_include_overlap=True)
    legacy_config = RewardConfig(protocol="legacy")
    trajectory_mismatches = 0
    invalid_trajectories = 0
    with (
        open_text(output / "per-window.jsonl", "w") as details,
        open_text(output / "per-trajectory.jsonl", "w") as trajectory_details,
    ):
        for (source, session), rows in sorted(groups.items()):
            if args.limit_per_source and source_trajectories[source] >= args.limit_per_source:
                continue
            run = "lrl-moss-m3b-init-" + source.replace("_", "-") + "-20261211-r1"
            if loaded_source != source:
                source_outputs = {}
                pattern = root + "/results/" + run + "/lrl-" + source.replace("_", "-") + "/w*/details.raw.jsonl"
                paths = sorted(bf.glob(pattern))
                if not paths:
                    raise ValueError(f"No frozen rollout files: {pattern}")
                for raw_path in paths:
                    with open_text(raw_path) as stream:
                        payload = stream.read()
                    frozen_hash.update(raw_path.encode())
                    frozen_hash.update(payload.encode())
                    for line in payload.splitlines():
                        item = json.loads(line)
                        if item["id"] in source_outputs:
                            raise ValueError("Duplicate frozen rollout session")
                        source_outputs[item["id"]] = item
                loaded_source = source
            raw = source_outputs[session]
            saved = sorted(raw["windows"], key=lambda window: window["index"])
            mapped = replay_windows(saved)
            for old in rows:
                if args.limit and trajectories >= args.limit:
                    break
                if args.limit_per_source and source_trajectories[source] >= args.limit_per_source:
                    break
                row = new_rows[old["traj_id"]]
                turns, words = reference_items(row["segments"], source=source, config=default)
                main_turns, _ = reference_items(row["segments"], source=source, config=main_config)
                legacy_turns, legacy_words = reference_items(
                    row["segments"],
                    source=source,
                    config=legacy_config,
                    offset=row["offset"],
                    audio_length=row["audio_length"],
                )
                trajectory_scores = defaultdict(list)
                trajectory_valid = True
                relative_windows = []
                for index, (lo, length) in enumerate(old["windows"]):
                    position = old["start_window"] + index
                    window, mapping = saved[position], mapped[position]
                    inverse = {global_id: local_id for local_id, global_id in mapping.local_to_global.items()}
                    hypothesis = [
                        Segment(item.start, item.end, inverse[item.speaker], item.text) for item in mapping.segments
                    ]
                    valid, _ = window_validity(
                        window["raw"],
                        truncated=bool(window.get("truncated")),
                        input_s=window["length"] + window["prefix_len"],
                    )
                    before = legacy.score_span(old["ref_segments"], old["ref_words"], hypothesis, lo, lo + length)
                    shifted = [
                        Segment(item.start - row["offset"], item.end - row["offset"], item.speaker, item.text)
                        for item in hypothesis
                    ]
                    start, end = lo - row["offset"], lo + length - row["offset"]
                    relative_windows.append(WindowOutput(index, start, end, shifted, valid))
                    after = score_span(turns, words, shifted, start, end, config=default, language=row["language"])
                    main = score_span(
                        main_turns, words, shifted, start, end, config=main_config, language=row["language"]
                    )
                    compatible = score_span(
                        legacy_turns,
                        legacy_words,
                        hypothesis,
                        lo,
                        lo + length,
                        config=legacy_config,
                        language=row["language"],
                    )
                    trajectory_valid &= valid
                    for label, scores in (("old", before), ("legacy", compatible), ("new", after), ("main", main)):
                        trajectory_scores[label].append(scores["score"])
                    entry = {
                        "id": row["id"],
                        "window": index,
                        "valid": valid,
                        "old": before,
                        "new": after,
                        "main": main,
                        "legacy": compatible,
                    }
                    if sessions:
                        offset = row["offset"]
                        absolute_turns = shifted_items(turns, offset)
                        absolute_words = shifted_items(words, offset)
                        trajectory_start = old["windows"][0][0]
                        trajectory_end = sum(old["windows"][-1])
                        original_words = sessions[(source, session)]["words"]
                        gap = default.effective(source)["ref_merge_gap_s"]
                        variants = {
                            "legacy_reference_new_engine": score_span(
                                old["ref_segments"], old["ref_words"], hypothesis, lo, lo + length
                            ),
                            "legacy_reference_relative": score_span(
                                shifted_items(old["ref_segments"], -offset),
                                shifted_items(old["ref_words"], -offset),
                                shifted,
                                start,
                                end,
                            ),
                            "new_reference_absolute_legacy_tokens": score_span(
                                absolute_turns, absolute_words, hypothesis, lo, lo + length
                            ),
                            "new_reference_relative_legacy_tokens": score_span(turns, words, shifted, start, end),
                            "new_reference_rttm_quantized": score_span(
                                quantized_turns(absolute_turns, trajectory_start, trajectory_end),
                                old["ref_words"],
                                hypothesis,
                                lo,
                                lo + length,
                            ),
                        }
                        for label, inclusive in (("strict_gap", False), ("inclusive_gap", True)):
                            reconstructed = full_turns(original_words, gap, inclusive)
                            variants["full_session_quantized_" + label] = score_span(
                                quantized_turns(reconstructed, trajectory_start, trajectory_end),
                                old["ref_words"],
                                hypothesis,
                                lo,
                                lo + length,
                            )
                        entry["diagnostic_variants"] = variants
                        for label, scores in variants.items():
                            for metric in ("der", "cpwer", "score"):
                                if abs(scores[metric] - before[metric]) > args.tolerance:
                                    diagnostic_mismatches[source][label + "_" + metric] += 1
                    for metric in ("der", "cpwer", "score"):
                        difference = abs(compatible[metric] - before[metric])
                        maximum[metric] = max(maximum[metric], difference)
                        if difference > args.tolerance:
                            mismatches[metric] += 1
                            if len(examples) < 12:
                                examples.append(
                                    {
                                        "id": row["id"],
                                        "window": index,
                                        "metric": metric,
                                        "old": before[metric],
                                        "legacy": compatible[metric],
                                    }
                                )
                        for label, scores in (("old", before), ("legacy", compatible), ("new", after), ("main", main)):
                            totals[source][label + "_" + metric] += scores[metric]
                    totals[source]["windows"] += 1
                    windows += 1
                    invalid += int(not valid)
                    details.write(json.dumps(entry, ensure_ascii=False) + "\n")
                rewards = {
                    label: sum(scores) / len(scores) if trajectory_valid else 0.0
                    for label, scores in trajectory_scores.items()
                }
                production = score_trajectory(row, relative_windows, config=legacy_config)
                trajectory_mismatches += int(
                    abs(rewards["old"] - production["score"]) > args.tolerance
                    or abs(sum(trajectory_scores["old"]) / len(relative_windows) - production["r_win"]) > args.tolerance
                )
                trajectory_details.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "valid": trajectory_valid,
                            "rewards": rewards,
                            "production_legacy": production,
                        }
                    )
                    + "\n"
                )
                invalid_trajectories += int(not trajectory_valid)
                for label, reward in rewards.items():
                    totals[source][label + "_trajectory_reward"] += reward
                trajectories += 1
                source_trajectories[source] += 1
            if args.limit and trajectories >= args.limit:
                break
    summary = {
        "trajectories": trajectories,
        "windows": windows,
        "invalid_windows": invalid,
        "invalid_trajectories": invalid_trajectories,
        "trajectory_reward_mismatches": trajectory_mismatches,
        "absolute_tolerance": args.tolerance,
        "mismatch_counts": dict(mismatches),
        "maximum_absolute_difference": dict(maximum),
        "passed": not any(mismatches.values()) and not trajectory_mismatches,
        "first_mismatches": examples,
        "source_sums": dict(totals),
        "diagnostic_mismatch_counts": dict(diagnostic_mismatches),
        "frozen_outputs_sha256": frozen_hash.hexdigest(),
        "legacy_code_sha256": hashlib.sha256(Path(args.legacy_code).read_bytes()).hexdigest(),
        "default_reward": default.effective("ami_train"),
        "legacy_reward": legacy_config.effective("ami_train"),
        "main_reward": main_config.effective("ami_train"),
    }
    (output / "regression-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
