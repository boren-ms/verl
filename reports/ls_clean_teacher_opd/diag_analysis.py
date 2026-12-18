"""Analyse the decode-only diagnostics for the LS clean-teacher proposal.

1. Oracle: best-of-16 temperature-1 samples per utterance (``oracle_best_err``) from the
   diagnostic validation dump -> corpus oracle WER, beside the greedy WER of the same run.
2. Decode variance: the same seed greedily decoded again versus seed@0 from control A's
   chain (corpus WER difference and the number of utterances whose error count changed).
3. Encoder gap: clean/noisy encoder (and projector) distances from encoder_distance.py,
   grouped by the simulation plan (none / RIR / clipping / bandwidth) and rank-correlated
   with the per-utterance error increment n_err(noisy) - n_err(clean) of seed@0.

Usage::

    python reports/ls_clean_teacher_opd/diag_analysis.py --diag diag0.jsonl --seed seed0.jsonl \
        --encoder 'encdist/shard*.jsonl' --plans clean=plan_clean.json --plans other=plan_other.json
"""

import argparse
import glob
import json
from collections import defaultdict

import numpy as np

NOISY = {"ls_test_clean_seed0": "ls_test_clean_original", "ls_test_other_seed0": "ls_test_other_original"}


def rows(path, sources):
    out = defaultdict(dict)
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            source = row["asr_data_source"]
            if source not in sources:
                continue
            detail = json.loads(row["asr_detail"])
            identifier = (detail.get("extra_info") or {}).get("id")
            assert identifier and identifier not in out[source], identifier
            out[source][identifier] = row
    return out


def corpus(counts):
    return 100 * sum(e for e, _ in counts) / sum(r for _, r in counts)


def rankdata(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = np.asarray(values)[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0
        start = end + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float))
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_spearman(x, y, draws=1000, seed=20261217):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    values = []
    for _ in range(draws):
        index = rng.integers(0, len(x), len(x))
        values.append(spearman(x[index], y[index]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def category(plan):
    kind = plan["augmentation"]["kind"]
    rir = plan["rir_uid"] != "none"
    labels = []
    if kind == "none" and not rir:
        labels.append("仅加噪（无RIR、无失真）")
    if rir:
        labels.append("有RIR")
    if kind == "clipping":
        labels.append("削波")
    if kind == "bandwidth_limitation":
        labels.append(f"带宽限制（low_fs={plan['augmentation'].get('low_fs')}）")
        labels.append("带宽限制（全部）")
    snr = plan.get("snr_dB")
    if snr is not None:
        edges = [(None, 5), (5, 10), (10, 15), (15, None)]
        for low, high in edges:
            if (low is None or snr >= low) and (high is None or snr < high):
                labels.append(f"SNR [{low if low is not None else '-inf'}, {high if high is not None else 'inf'}) dB")
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--plans", action="append", default=[])
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()
    result = {}
    diag = rows(arguments.diag, set(NOISY))
    seed = rows(arguments.seed, set(NOISY) | set(NOISY.values()))
    for source, clean_source in NOISY.items():
        greedy = [(float(r["n_err"]), float(r["n_ref"])) for r in diag[source].values()]
        oracle = [(float(r["oracle_best_err"]), float(r["oracle_ref"])) for r in diag[source].values()]
        sampled_mean = [(float(r["oracle_mean_err"]), float(r["oracle_ref"])) for r in diag[source].values()]
        assert all(g[1] == o[1] for g, o in zip(greedy, oracle, strict=True))
        ids = sorted(diag[source])
        assert set(ids) == set(seed[source]), f"{source}: utterance sets differ from seed@0"
        seed_counts = [(float(seed[source][i]["n_err"]), float(seed[source][i]["n_ref"])) for i in ids]
        rerun_counts = [(float(diag[source][i]["n_err"]), float(diag[source][i]["n_ref"])) for i in ids]
        changed = sum(a[0] != b[0] for a, b in zip(seed_counts, rerun_counts, strict=True))
        clean = [(float(seed[clean_source][i]["n_err"]), float(seed[clean_source][i]["n_ref"])) for i in ids]
        result[source] = {
            "utterances": len(ids),
            "seed0_greedy_wer": corpus(seed_counts),
            "rerun_greedy_wer": corpus(rerun_counts),
            "rerun_relative_change": 1 - corpus(rerun_counts) / corpus(seed_counts),
            "utterances_with_changed_errors": changed,
            "sampled_mean_wer_t1": corpus(sampled_mean),
            "oracle16_wer": corpus(oracle),
            "clean_greedy_wer": corpus(clean),
            "oracle_gain_vs_greedy": 1 - corpus(oracle) / corpus(seed_counts),
            "oracle_werr_vs_clean": 1 - corpus(oracle) / corpus(clean),
        }
    if arguments.encoder:
        plans = {}
        for item in arguments.plans:
            _, path = item.split("=", 1)
            plans.update({row["id"]: row for row in json.load(open(path))})
        records = [json.loads(line) for path in sorted(glob.glob(arguments.encoder)) for line in open(path)]
        groups = defaultdict(lambda: defaultdict(list))
        per_layer = defaultdict(lambda: ([], []))
        for record in records:
            source, identifier = record["source"], record["id"]
            noisy_row = seed[source][identifier]
            clean_row = seed[NOISY[source]][identifier]
            delta = float(noisy_row["n_err"]) - float(clean_row["n_err"])
            for layer in ("encoder", "projector"):
                for metric in ("frame_cos", "pooled_cos", "rel_l2"):
                    xs, ys = per_layer[(layer, metric)]
                    xs.append(record[layer][metric])
                    ys.append(delta)
            for label in ["全部", *category(plans[identifier])]:
                group = groups[label]
                group["frame_cos"].append(record["encoder"]["frame_cos"])
                group["projector_frame_cos"].append(record["projector"]["frame_cos"])
                group["noisy_err"].append(float(noisy_row["n_err"]))
                group["clean_err"].append(float(clean_row["n_err"]))
                group["ref"].append(float(noisy_row["n_ref"]))
        result["encoder_correlation"] = {
            f"{layer}/{metric}": {
                "spearman": spearman(xs, ys),
                "ci95": bootstrap_spearman(xs, ys),
                "n": len(xs),
            }
            for (layer, metric), (xs, ys) in per_layer.items()
        }
        result["encoder_groups"] = {
            label: {
                "n": len(group["ref"]),
                "encoder_frame_cos_mean": float(np.mean(group["frame_cos"])),
                "projector_frame_cos_mean": float(np.mean(group["projector_frame_cos"])),
                "noisy_wer": 100 * sum(group["noisy_err"]) / sum(group["ref"]),
                "clean_wer": 100 * sum(group["clean_err"]) / sum(group["ref"]),
                "error_increment_per_100_words": 100
                * (sum(group["noisy_err"]) - sum(group["clean_err"]))
                / sum(group["ref"]),
            }
            for label, group in groups.items()
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if arguments.json:
        json.dump(result, open(arguments.json, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
