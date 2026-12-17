"""Analyze recovered URGENT24 noise offsets without transcripts or WER."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def holm_adjust(probabilities):
    ordered = sorted(range(len(probabilities)), key=probabilities.__getitem__)
    adjusted = [0.0] * len(probabilities)
    previous = 0.0
    for rank, index in enumerate(ordered):
        previous = max(previous, min(1.0, probabilities[index] * (len(probabilities) - rank)))
        adjusted[index] = previous
    return adjusted


def source_family(identifier):
    if identifier.startswith("tut_"):
        return "TUT"
    return "WHAM" if identifier.startswith("file") else "DEMAND"


def relative_position(offset, noise_frames, speech_frames):
    margin = noise_frames - speech_frames
    if margin <= 0:
        return None
    if not 0 <= offset < margin:
        raise ValueError("Offset outside the public exclusive-upper crop domain")
    return offset / margin


def verified_rows(root):
    import numpy as np

    with (root / "meta.tsv").open() as stream:
        metadata = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    if len(metadata) != 1000 or len({item["id"] for item in metadata}) != 1000:
        raise ValueError("Expected the complete 1000-row non-blind test metadata")
    sources = {item["official_uid"]: item for item in json.loads((root / "provenance.json").read_text())["sources"]}
    offsets = {item["id"]: item for item in json.loads((root / "offsets.json").read_text())}
    verified = {item["id"]: item for item in json.loads((root / "waveforms.json").read_text())["measurements"]}
    results = []
    excluded = []
    for item in metadata:
        identifier = item["id"]
        check = verified.get(identifier, {})
        source = sources[item["noise_uid"]]
        sample_rate = int(item["fs"])
        source_frames = round(source["duration_s"] * source["sample_rate"])
        noise_frames = int(np.ceil(source_frames * sample_rate / source["sample_rate"]))
        speech_frames = int(item["length"])
        offset = int(offsets[identifier]["offset"])
        result = {
            "id": identifier,
            "noise_uid": item["noise_uid"],
            "offset": offset,
            "noise_frames": noise_frames,
            "speech_frames": speech_frames,
            "fs": sample_rate,
            "noise_seconds": noise_frames / sample_rate,
            "speech_seconds": speech_frames / sample_rate,
            "snr_db": float(item["snr_dB"]),
            "augmentation": "bandwidth_limitation"
            if item["augmentation"].startswith("bandwidth_limitation")
            else item["augmentation"].split("(")[0],
            "family": source_family(item["noise_uid"]),
            "rir": item["rir_uid"] != "none",
            "r": relative_position(offset, noise_frames, speech_frames),
            "waveform_correlation": check.get("waveform_correlation", 0),
        }
        if result["waveform_correlation"] < 0.99:
            excluded.append({**result, "r": None, "reason": "waveform_correlation_below_0.99"})
        else:
            results.append(result)
    return results, excluded


def predefined_rules(rows):
    import numpy as np

    candidates = defaultdict(dict)
    for row in rows:
        margin = abs(row["noise_frames"] - row["speech_frames"])
        if not margin:
            continue
        identifier = int(row["id"].split("_")[-1])
        noise_seed = int(re.findall(r"\d+", row["noise_uid"])[-1])
        values = {
            "start": 0,
            "middle": margin // 2,
            "end": margin - 1,
            "RandomState_fileid": int(np.random.RandomState(identifier).randint(margin)),
            "random_Random_fileid": random.Random(identifier).randrange(margin),
            "default_rng_noise_numeric_id": int(np.random.default_rng(noise_seed).integers(margin)),
        }
        for seed in (0, 1, 42):
            values[f"default_rng_fileid_plus_{seed}"] = int(np.random.default_rng(identifier + seed).integers(margin))
        for name, value in values.items():
            candidates[name][row["id"]] = value
    for order in ("fileid", "lexicographic"):
        ordered = sorted(rows, key=lambda row: int(row["id"].split("_")[-1]) if order == "fileid" else row["id"])
        for seed in (0, 1, 42):
            generator = np.random.default_rng(seed)
            for row in ordered:
                margin = abs(row["noise_frames"] - row["speech_frames"])
                if margin:
                    candidates[f"shared_rng_{seed}_{order}"][row["id"]] = int(generator.integers(margin))
    identifiable = [row for row in rows if row["r"] is not None]
    output = []
    for name, predictions in candidates.items():
        exact = sum(abs(predictions[row["id"]] - row["offset"]) <= 1 for row in identifiable)
        output.append(
            {
                "rule": name,
                "count": len(identifiable),
                "matched_within_1_sample": exact,
                "fraction": exact / len(identifiable),
            }
        )
    aligned = sum(min(row["offset"] % row["fs"], (-row["offset"]) % row["fs"]) <= 1 for row in identifiable)
    output.append(
        {
            "rule": "whole_second_grid",
            "count": len(identifiable),
            "matched_within_1_sample": aligned,
            "fraction": aligned / len(identifiable),
        }
    )
    return sorted(output, key=lambda item: -item["fraction"])


def offset_statistics(root):
    import matplotlib
    import numpy as np
    from scipy import stats

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, excluded = verified_rows(root)
    eligible = [row for row in rows if row["r"] is not None]
    subgroups = {"all": eligible}
    for key in ("family", "augmentation", "fs"):
        for value in sorted({row[key] for row in eligible}):
            subgroups[f"{key}/{value}"] = [row for row in eligible if row[key] == value]
    tests = []
    for name, selected in subgroups.items():
        outcome = stats.kstest([row["r"] for row in selected], "uniform")
        tests.append({"group": name, "count": len(selected), "D": float(outcome.statistic), "p": float(outcome.pvalue)})
    for item, probability in zip(tests[1:], holm_adjust([item["p"] for item in tests[1:]]), strict=True):
        item["holm_p"] = probability
    relationships = {}
    for key in ("noise_seconds", "speech_seconds", "fs", "snr_db"):
        outcome = stats.spearmanr([row["r"] for row in eligible], [row[key] for row in eligible])
        relationships[key] = {"spearman_rho": float(outcome.statistic), "p": float(outcome.pvalue)}
    for key in ("augmentation", "family"):
        samples = [
            [row["r"] for row in eligible if row[key] == value] for value in sorted({row[key] for row in eligible})
        ]
        outcome = stats.kruskal(*samples)
        relationships[key] = {"kruskal_H": float(outcome.statistic), "p": float(outcome.pvalue)}
    rules = predefined_rules(rows + excluded)
    output = {
        "verified": len(rows),
        "excluded": excluded,
        "identifiable_long_noise": len(eligible),
        "short_or_equal_phase_ambiguous": len(rows) - len(eligible),
        "ks_tests": tests,
        "relationships": relationships,
        "rules": rules,
        "ks_gate": tests[0]["p"] < 0.01
        or any(item["count"] >= 100 and item.get("holm_p", 1) < 0.01 for item in tests[1:]),
        "rule_gate": any(item["fraction"] >= 0.8 for item in rules),
    }
    for name, value in (("verified_offsets.json", rows), ("offset_statistics.json", output)):
        (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, key in zip(axes.flat, (None, "family", "augmentation", "fs"), strict=True):
        if key is None:
            axis.hist([row["r"] for row in eligible], bins=np.linspace(0, 1, 11), density=True, alpha=0.65)
            axis.set_title(f"Verified long-noise offsets n={len(eligible)}")
        else:
            for value in sorted({row[key] for row in eligible}):
                selected = [row["r"] for row in eligible if row[key] == value]
                axis.hist(
                    selected,
                    bins=np.linspace(0, 1, 11),
                    density=True,
                    histtype="step",
                    label=f"{value} n={len(selected)}",
                )
            axis.legend(fontsize=8)
            axis.set_title(key)
        axis.axhline(1, color="black", linestyle="--")
        axis.set_xlabel("r = offset / (noise frames - speech frames)")
        axis.set_ylabel("Density")
    figure.tight_layout()
    figure.savefig(root / "offset_histograms.png", dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, key in zip(axes, ("noise_seconds", "speech_seconds", "snr_db"), strict=True):
        axis.scatter([row[key] for row in eligible], [row["r"] for row in eligible], s=6, alpha=0.4)
        axis.set_xlabel(key)
        axis.set_ylabel("Relative crop position")
    figure.tight_layout()
    figure.savefig(root / "offset_relationships.png", dpi=140)
    plt.close(figure)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


def paired_signal_statistics(records):
    import numpy as np
    from scipy import stats

    metrics = ("raw_rms", "frame_energy_cv", "silero_speech_fraction", "rolloff95_hz", "normalized_spectral_l1_change")
    summaries = {}
    for group in ("all", "none", "TUT_none", "DEMAND_none", "WHAM_none"):
        selected = [
            row
            for row in records
            if group == "all"
            or (row["augmentation"] == "none" and (group == "none" or row["family"] == group.split("_")[0]))
        ]
        if not selected:
            continue
        comparisons = []
        for metric in metrics:
            clustered = defaultdict(list)
            for row in selected:
                clustered[row["noise_uid"]].append(row["official"][metric] - row["random_mean"][metric])
            differences = np.array([np.mean(values) for values in clustered.values()])
            probability = float(stats.wilcoxon(differences).pvalue) if np.any(differences) else 1.0
            direction = float(np.sign(np.median(differences)))
            comparisons.append(
                {
                    "metric": metric,
                    "utterances": len(selected),
                    "noise_UIDs": len(differences),
                    "official_mean": float(np.mean([row["official"][metric] for row in selected])),
                    "random_mean": float(np.mean([row["random_mean"][metric] for row in selected])),
                    "median_UID_delta": float(np.median(differences)),
                    "p": probability,
                    "same_signed_fraction": float(np.mean(np.sign(differences) == direction)) if direction else 0.0,
                }
            )
        for item, adjusted in zip(comparisons, holm_adjust([item["p"] for item in comparisons]), strict=True):
            item["holm_p"] = adjusted
        summaries[group] = comparisons
    tut = {item["metric"]: item for item in summaries.get("TUT_none", [])}
    consistent = [
        item["metric"]
        for item in summaries.get("none", [])
        if item["holm_p"] < 0.01
        and item["same_signed_fraction"] >= 0.6
        and item["metric"] in tut
        and item["median_UID_delta"] * tut[item["metric"]]["median_UID_delta"] > 0
    ]
    return {"groups": summaries, "consistent_significant_metrics": consistent, "signal_gate": len(consistent) >= 2}


def plot_signal_comparison(records, destination):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [row for row in records if row["augmentation"] == "none"]
    metrics = ("raw_rms", "frame_energy_cv", "silero_speech_fraction", "rolloff95_hz", "normalized_spectral_l1_change")
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, metric in zip(axes.flat, metrics, strict=False):
        clustered = defaultdict(list)
        for row in selected:
            clustered[row["noise_uid"]].append(row["official"][metric] - row["random_mean"][metric])
        differences = [float(np.mean(values)) for values in clustered.values()]
        axis.hist(differences, bins=25, alpha=0.7)
        axis.axvline(0, color="black", linestyle="--")
        axis.set_title(metric)
        axis.set_xlabel("Official - mean of 8 same-file random crops")
        axis.set_ylabel("Noise UIDs")
    axes.flat[-1].axis("off")
    figure.suptitle(f"None group: paired differences, {len(selected)} utterances; clustered by noise UID")
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    offset_statistics(args.root)


if __name__ == "__main__":
    main()
