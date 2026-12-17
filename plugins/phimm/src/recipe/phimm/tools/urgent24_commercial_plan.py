"""Freeze signal-only commercial noise matches and reproducible rendering plans."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from recipe.phimm.tools.urgent24_commercial_noise import METRICS, compare
from recipe.phimm.tools.urgent24_simulate import read_meta, sample_stratified_plan, write_json, write_meta


def match_noise(targets, candidates, neighbors=5):
    if not targets or not candidates:
        raise ValueError("Noise matching requires nonempty targets and approved candidates")
    target_values = np.array([[row[field] for field in METRICS] for row in targets])
    candidate_values = np.array([[row[field] for field in METRICS] for row in candidates])
    if not np.isfinite(target_values).all() or not np.isfinite(candidate_values).all():
        raise ValueError("Noise statistics must be finite")
    lower, upper = np.percentile(target_values, [25, 75], axis=0)
    scale = np.maximum(upper - lower, [0.02, 250, 0.02, 0.25, 0.05])
    importance = np.array([4.0, 1.0, 1.0, 1.0, 1.0])
    matches = {}
    for row, values in zip(targets, target_values, strict=True):
        identifier = row.get("uid", row.get("id"))
        if not identifier:
            raise ValueError("Every official noise statistic requires an identifier")
        distance = np.sum(importance * ((candidate_values - values) / scale) ** 2, axis=1)
        selected = np.argsort(distance, kind="stable")[:neighbors]
        weights = np.exp(-0.5 * (distance[selected] - distance[selected[0]]))
        weights /= weights.sum()
        matches[identifier] = [
            {"candidate_id": candidates[index]["id"], "probability": float(weight), "distance": float(distance[index])}
            for index, weight in zip(selected, weights, strict=True)
        ]
    return {
        "metrics": list(METRICS),
        "iqr_scale": scale.tolist(),
        "importance": importance.tolist(),
        "neighbors": neighbors,
        "matches": matches,
        "selection": "Signal statistics only; no transcripts, hypotheses or WER",
    }


def plan_variant(rows, matching, candidates, rir_paths, seed, snr_offsets, category_weights):
    randomizer = np.random.default_rng(seed)
    candidate_by_id = {row["id"]: row for row in candidates}
    original_noise = sorted({row["noise_uid"] for row in rows})
    planned = sample_stratified_plan(rows, seed, original_noise, True, True, True)
    noise_paths = {}
    selected_records = []
    for identifier in original_noise:
        options = matching["matches"][identifier]
        probabilities = np.array(
            [
                option["probability"] * category_weights.get(candidate_by_id[option["candidate_id"]]["category"], 1.0)
                for option in options
            ]
        )
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or probabilities.sum() <= 0:
            raise ValueError("Category weights must yield nonnegative finite probabilities with positive sum")
        probabilities /= probabilities.sum()
        selected = options[int(randomizer.choice(len(options), p=probabilities))]
        candidate = candidate_by_id[selected["candidate_id"]]
        noise_paths[identifier] = candidate["local_path"]
        selected_records.append(
            {
                "official_uid": identifier,
                "candidate_id": candidate["id"],
                "category": candidate["category"],
                "distance": selected["distance"],
            }
        )
    selected_by_uid = {row["official_uid"]: row for row in selected_records}
    for row in planned:
        category = selected_by_uid[row["noise_uid"]]["category"]
        offset = snr_offsets.get(category, 0.0)
        if not np.isfinite(offset):
            raise ValueError("SNR offsets must be finite")
        row["snr_dB"] = str(float(row["snr_dB"]) + offset)
        if row["rir_uid"] != "none":
            if row["rir_uid"] not in rir_paths:
                raise ValueError("Missing commercial RIR mapping")
            row["rir_uid"] = "commercial_" + row["rir_uid"]
    return planned, noise_paths, selected_records


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--noise-root", type=Path, required=True)
    parser.add_argument("--rir-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--knobs", type=Path)
    args = parser.parse_args()
    targets = json.loads((args.noise_root / "official_statistics_weighted.json").read_text())
    candidates = json.loads((args.noise_root / "candidate_statistics.json").read_text())
    matching = match_noise(targets, candidates)
    configuration = json.loads((args.rir_root / "rir_signal_configuration.json").read_text())
    rir_candidates = {}
    for filename in ["but_statistics.json", "synthetic_statistics.json"]:
        rir_candidates.update({row["id"]: row for row in json.loads((args.rir_root / filename).read_text())})
    rir_paths = {
        row["target_id"]: rir_candidates[row["candidate_id"]]["local_path"]
        for row in configuration["selection"]["assignments"]
    }
    knobs = (
        json.loads(args.knobs.read_text())
        if args.knobs
        else {
            "snr_offsets": dict.fromkeys(["crowd", "transport", "urban", "indoor", "nature"], 0.0),
            "category_weights": {},
            "late_gain": 1.0,
        }
    )
    rows, noises, selection = plan_variant(
        read_meta(args.meta),
        matching,
        candidates,
        rir_paths,
        args.seed,
        knobs["snr_offsets"],
        knobs["category_weights"],
    )
    selected_by_uid = {row["official_uid"]: row for row in selection}
    args.root.mkdir(parents=True, exist_ok=False)
    write_meta(args.root / "meta.tsv", rows)
    write_json(args.root / "noise_signal_matching.json", matching)
    write_json(args.root / "noise_selection.json", selection)
    write_json(args.root / "knobs.json", knobs)
    candidate_by_id = {row["id"]: row for row in candidates}
    matched_candidates = [
        {
            **candidate_by_id[selected_by_uid[row.get("uid", row.get("id"))]["candidate_id"]],
            "category": "matched_" + row["source_family"],
        }
        for row in targets
    ]
    matched_root = args.root / "matched_statistics"
    matched_root.mkdir()
    write_json(matched_root / "matched_statistics_weighted.json", matched_candidates)
    write_json(matched_root / "summary.json", compare(matched_root, targets, matched_candidates))
    with (args.root / "noises.scp").open("w") as stream:
        for identifier, path in noises.items():
            stream.write(f"{identifier} {sf.info(path).samplerate} {path}\n")
    official = json.loads((args.rir_root / "official_statistics.json").read_text())
    with (args.root / "rirs.scp").open("w") as stream:
        for row in official:
            stream.write(f"{row['id']} {sf.info(row['local_path']).samplerate} {row['local_path']}\n")
        for identifier, path in rir_paths.items():
            stream.write(f"commercial_{identifier} {sf.info(path).samplerate} {path}\n")
    write_json(
        args.root / "plan_summary.json",
        {
            "seed": args.seed,
            "noise_categories_unique_uids": dict(Counter(row["category"] for row in selection)),
            "noise_categories_meta_weighted": dict(
                Counter(selected_by_uid[row["noise_uid"]]["category"] for row in rows)
            ),
            "rir_donors": len(rir_paths),
            "reference_inverse_only": True,
            "regularization": 1e-8,
            "calibration_inputs": "dev only; this plan uses no WER",
            "knobs": knobs,
        },
    )


if __name__ == "__main__":
    main()
