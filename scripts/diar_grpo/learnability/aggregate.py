"""Micro error rates, paired session bootstrap, and reward-selected best-of-n."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def vector(result):
    d, t = result["der"], result["text"]
    return np.array(
        [
            d["missed_speaker_time"] + d["falarm_speaker_time"] + d["speaker_error_time"],
            d["scored_speaker_time"],
            t["cp_errors"],
            t["length"],
        ],
        dtype=float,
    )


def compare(pairs, seed, stratified=False):
    # Resample original sessions, retaining every sampled window and its paired outputs.
    clusters = defaultdict(lambda: np.zeros((2, 4)))
    for session, baseline, candidate in pairs:
        clusters[session] += np.stack((baseline, candidate))
    values = np.stack(list(clusters.values()))
    total = values.sum(axis=0)
    rates = 100 * total[:, (0, 2)] / total[:, (1, 3)]
    rng = np.random.default_rng(seed)
    if stratified:
        strata = defaultdict(list)
        for i, session in enumerate(clusters):
            strata[session[0]].append(i)
        indices = np.concatenate(
            [np.array(ix)[rng.integers(len(ix), size=(10000, len(ix)))] for ix in strata.values()], axis=1
        )
    else:
        indices = rng.integers(len(values), size=(10000, len(values)))
    draws = values[indices].sum(axis=1)
    bootstrap = 100 * draws[:, :, (0, 2)] / draws[:, :, (1, 3)]
    diff = bootstrap[:, 0] - bootstrap[:, 1]
    gain = 100 * (1 - bootstrap[:, 1] / bootstrap[:, 0])
    result = {}
    for i, metric in enumerate(("DER", "cp")):
        a, b = rates[:, i]
        result[metric] = {
            "A": a,
            "B": b,
            "gain_percent": 100 * (1 - b / a),
            "improvement_pp": a - b,
            "ci95_pp": np.quantile(diff[:, i], [0.025, 0.975]).tolist(),
            "ci95_gain_percent": np.quantile(gain[:, i], [0.025, 0.975]).tolist(),
        }
    return {"windows": len(pairs), "sessions": len(values), **result}


def aggregate(out):
    records = []
    for shard in range(8):
        records.extend(json.loads((out / f"scored-{shard}.json").read_text()))
    assert len(records) == 150 * 33
    by_id = defaultdict(list)
    for record in records:
        by_id[record["id"]].append(record)
    reports = []
    overall_pairs = defaultdict(list)
    for source in sorted({r["source"] for r in records}):
        windows = [
            sorted(rs, key=lambda r: (r["temperature"], r["candidate"]))
            for rs in by_id.values()
            if rs[0]["source"] == source
        ]
        assert len(windows) == 50
        for temperature in (1.0, 1.2):
            pairs = defaultdict(list)
            stds, valid_stds, sampled, greedy = [], [], [], []
            oracle_pairs = []
            for window in windows:
                g = next(r for r in window if r["temperature"] == 0)
                samples = [r for r in window if r["temperature"] == temperature]
                assert len(samples) == 16
                stds.append(float(np.std([r["score"] for r in samples], ddof=0)))
                valid_scores = [r["score"] for r in samples if r["valid"]]
                if len(valid_scores) >= 2:
                    valid_stds.append(float(np.std(valid_scores, ddof=0)))
                sampled.extend(samples)
                greedy.append(g)
                if g["empty_reference"]:
                    continue  # Frozen md-eval ignores recording IDs without reference RTTM speech.
                gv = vector(g)
                for n in (8, 16):
                    # The highest wvote reward selects the output; ties keep the earliest sample.
                    chosen = max(samples[:n], key=lambda r: r["score"])
                    pairs[f"best_of_{n}"].append((g["session"], gv, vector(chosen)))
                pairs["sample_mean"].append((g["session"], gv, np.stack([vector(r) for r in samples]).mean(axis=0)))
                oracle = min(samples, key=lambda r: vector(r)[0])  # Same reference denominator within a window.
                oracle_pairs.append((g["session"], gv, vector(oracle)))
            report = {
                "source": source,
                "temperature": temperature,
                "std_score": {
                    "mean": float(np.mean(stds)),
                    "p50": float(np.median(stds)),
                    "p90": float(np.quantile(stds, 0.9)),
                    "zero_fraction": float(np.mean(np.array(stds) == 0)),
                    "valid_only_mean": float(np.mean(valid_stds)) if valid_stds else None,
                    "valid_only_groups": len(valid_stds),
                },
                "sample_parse_failure_rate": sum(r["invalid_reason"] in ("unparsed", "bad_time") for r in sampled)
                / len(sampled),
                "sample_truncation_rate": sum(r["finish_reason"] == "length" for r in sampled) / len(sampled),
                "greedy_parse_failure_rate": sum(r["invalid_reason"] in ("unparsed", "bad_time") for r in greedy)
                / len(greedy),
                "greedy_truncation_rate": sum(r["finish_reason"] == "length" for r in greedy) / len(greedy),
                "sample_count": len(sampled),
                "greedy_count": len(greedy),
                "error_metric_windows": len(pairs["best_of_16"]),
                "empty_reference_windows": sum(g["empty_reference"] for g in greedy),
            }
            report.update({name: compare(ps, 20261219) for name, ps in pairs.items()})
            for name, ps in pairs.items():
                overall_pairs[temperature, name].extend(((source, session), g, c) for session, g, c in ps)
            report["DER_oracle16_reference_only"] = compare(oracle_pairs, 20261219)
            best = report["best_of_16"]["DER"]
            report["learnability_gate_pass"] = best["improvement_pp"] >= 0.3 and best["ci95_pp"][0] > 0
            reports.append(report)
    overall = {}
    for (temperature, name), ps in overall_pairs.items():
        comparison = compare(ps, 20261219, stratified=True)
        comparison.pop("cp")  # English cpWER and Chinese cpCER have different units.
        overall.setdefault(str(temperature), {})[name] = comparison
    for temperature, comparisons in overall.items():
        best = comparisons["best_of_16"]["DER"]
        comparisons["learnability_gate_pass"] = best["improvement_pp"] >= 0.3 and best["ci95_pp"][0] > 0
    result = {
        "bootstrap": {
            "unit": "original session, paired, within source",
            "draws": 10000,
            "seed": 20261219,
            "ci": "percentile 95%",
        },
        "selection": "maximum wvote score; first 8 nested in 16; first candidate breaks ties",
        "overall_DER_stratified": overall,
        "reports": reports,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    aggregate(p.parse_args().out)
