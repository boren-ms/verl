import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from scripts.e22_hard_segs.bridge_audit import BASELINE, ENGLISH, LONG, corpus_counts, loaded
from scripts.e22_hard_segs.frozen_scorer import provenance
from scripts.e22_hard_segs.filter_selected import scorer_provenance
from scripts.e22_hard_segs.baseline_cache import cache_provenance


def paired_result(baseline, candidate, seed=0, repetitions=2000, keep_samples=False):
    errors_baseline = np.asarray(baseline["rescored_parent_errors"])
    errors_candidate = np.asarray(candidate["rescored_parent_errors"])
    references = np.asarray(baseline["rescored_parent_references"])
    assert np.array_equal(references, candidate["rescored_parent_references"])
    baseline_wer = baseline["rescored_wer"]
    candidate_wer = candidate["rescored_wer"]
    assert baseline_wer > 0
    generator = np.random.default_rng(seed)
    gains = []
    samples_baseline = []
    samples_candidate = []
    for _ in range(repetitions):
        indices = generator.integers(0, len(references), len(references))
        reference_words = references[indices].sum()
        first = errors_baseline[indices].sum() / reference_words
        second = errors_candidate[indices].sum() / reference_words
        if first == 0:
            raise ValueError("bootstrap baseline 错误数为零，不能计算相对收益")
        gains.append(1 - second / first)
        samples_baseline.append(first)
        samples_candidate.append(second)
    result = {"baseline_wer": baseline_wer, "candidate_wer": candidate_wer,
              "relative_gain": 1 - candidate_wer / baseline_wer,
              "relative_gain_ci95": np.quantile(gains, [.025, .975]).tolist(),
              "baseline_counts": baseline["rescored_dsi"], "candidate_counts": candidate["rescored_dsi"],
              "parents": len(references)}
    if keep_samples:
        result["bootstrap_samples"] = (samples_baseline, samples_candidate)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--benchmark-parents", type=int)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--identity-pairs", type=Path)
    arguments = parser.parse_args()
    if arguments.baseline_cache and arguments.benchmark_parents:
        parser.error("--baseline-cache 与 --benchmark-parents 不能同时使用")
    arguments.output.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    report = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "baseline": BASELINE,
              "candidate": str(arguments.candidate), "main_scorer": provenance(),
              "online_scorer": scorer_provenance(), "datasets": {}, "workers": arguments.workers,
              "n_boot": 2000, "seed": 0,
              "note_zh": "桥接双边使用相同 scorer；E7 为主口径，online 为附表，评分差不计入链路差。"}
    report["identity_pairs"] = str(arguments.identity_pairs) if arguments.identity_pairs else None
    report["identity_note_zh"] = "一一映射要求音频、ground_truth和全部非空参考字段一致；仅SPGI明确记录的提示/gt_output风格差保留并计入链路差，不改变参考文本。"
    bootstrap_samples = {scorer: {} for scorer in ("e7", "current")}
    generators = {scorer: np.random.default_rng(0) for scorer in bootstrap_samples}
    for source in LONG + ENGLISH:
        source_started = time.monotonic()
        baseline = loaded(BASELINE + source + "/0.jsonl") if not arguments.baseline_cache else None
        candidate = baseline if arguments.benchmark_parents else loaded(arguments.candidate / source / "0.jsonl")
        if arguments.identity_pairs:
            pairs = json.loads((arguments.identity_pairs / (source + ".json")).read_text())
            assert set(pairs) == set(candidate) and len(set(pairs.values())) == len(candidate)
            candidate = {pairs[key]: value for key, value in candidate.items()}
        if baseline is not None:
            assert set(baseline) == set(candidate), (source, len(baseline), len(candidate))
        keys = sorted(candidate)
        if arguments.benchmark_parents:
            keys = keys[:arguments.benchmark_parents]
        aligned_baseline = {key: baseline[key] for key in keys} if baseline is not None else None
        aligned_candidate = {key: candidate[key] for key in keys}
        result = {}
        timings = {"load_seconds": time.monotonic() - source_started}
        for scorer in ("e7", "current"):
            scoring_started = time.monotonic()
            if arguments.baseline_cache:
                cached = json.loads((arguments.baseline_cache / (source + "-" + scorer + ".json")).read_text())
                assert cached["provenance"] == cache_provenance(scorer)
                assert set(cached["parent_counts"]) == set(keys)
                parents = [cached["parent_counts"][key] for key in keys]
                first = {"rescored_parent_counts": parents, "rescored_dsi": cached["counts"],
                         "rescored_wer": cached["wer"], "rescored_parent_errors": [row["n_err"] for row in parents],
                         "rescored_parent_references": [row["n_ref"] for row in parents]}
            else:
                first = corpus_counts(aligned_baseline, workers=arguments.workers, scorer=scorer, keep_parent_counts=True)
            second = corpus_counts(aligned_candidate, workers=arguments.workers, scorer=scorer, keep_parent_counts=True)
            result[scorer] = paired_result(first, second, seed=generators[scorer], keep_samples=True)
            bootstrap_samples[scorer][source] = result[scorer].pop("bootstrap_samples")
            timings[scorer + "_seconds"] = time.monotonic() - scoring_started
            recording_scores = [{"reference_key": key,
                                 "baseline": first["rescored_parent_counts"][index],
                                 "candidate": second["rescored_parent_counts"][index]}
                                for index, key in enumerate(keys)]
            (arguments.output / (source + "-" + scorer + "-parents.jsonl")).write_text(
                "".join(json.dumps(row) + "\n" for row in recording_scores))
        result["scorer_effect"] = {
            group + "_relative_gain_online_vs_e7": 1 - result["current"][group + "_wer"] / result["e7"][group + "_wer"]
            for group in ("baseline", "candidate")}
        report["datasets"][source] = result
        result["timings"] = timings
        report["elapsed_seconds"] = time.monotonic() - started
        (arguments.output / "dual-scorer-bridge.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({"source": source, "seconds": report["elapsed_seconds"], **result}, ensure_ascii=False), flush=True)
        if arguments.benchmark_parents:
            break
    gains = {source: values["e7"]["relative_gain"] for source, values in report["datasets"].items()}
    complete = not arguments.benchmark_parents and set(gains) == set(LONG + ENGLISH)
    if complete:
        report["equal_weight_means"] = {}
        for group, sources in (("openlong_3", LONG), ("english_9", ENGLISH)):
            report["equal_weight_means"][group] = {}
            for scorer in bootstrap_samples:
                first = np.mean([report["datasets"][source][scorer]["baseline_wer"] for source in sources])
                second = np.mean([report["datasets"][source][scorer]["candidate_wer"] for source in sources])
                first_samples = np.mean([bootstrap_samples[scorer][source][0] for source in sources], axis=0)
                second_samples = np.mean([bootstrap_samples[scorer][source][1] for source in sources], axis=0)
                report["equal_weight_means"][group][scorer] = {
                    "baseline_wer": float(first), "candidate_wer": float(second),
                    "relative_gain": float(1 - second / first),
                    "relative_gain_ci95": np.quantile(1 - second_samples / first_samples, [.025, .975]).tolist()}
    report["gate"] = {"complete": complete, "main_scorer_relative_gains": gains, "absolute_threshold": .011,
                      "exceeded_datasets": [source for source, gain in gains.items() if abs(gain) >= .011],
                      "passed": complete and all(abs(gain) < .011 for gain in gains.values())}
    (arguments.output / "dual-scorer-bridge.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report["gate"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
