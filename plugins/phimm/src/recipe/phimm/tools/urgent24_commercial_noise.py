"""Compare approved noise candidates to source-separated official signal statistics."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from recipe.phimm.tools.urgent24_commercial import license_tier
from recipe.phimm.tools.urgent24_commercial_signal import noise_statistics
from recipe.phimm.tools.urgent24_simulate import read_meta, write_json

METRICS = (
    "speech_fraction_silero",
    "rolloff95_hz",
    "spectral_flatness",
    "short_time_energy_cv",
    "normalized_spectral_l1_change",
)


def measure(record, root, model):
    import blobfile as bf
    import soundfile as sf

    record = dict(record)
    if "blob" in record:
        target = root / "audio" / (record["id"] + Path(record["blob"]).suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            bf.copy(record["blob"], str(target))
        if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Noise digest mismatch: " + record["id"])
        record["local_path"] = str(target)
    waveform, sample_rate = sf.read(record["local_path"], dtype="float32", always_2d=True)
    return {**record, **noise_statistics(waveform[:, 0], sample_rate, model)}


def prepare_candidates(but_path, receipts_path, fsd_manifest=None):
    eligibility = json.loads(but_path.read_text())
    rows = []
    for row in eligibility["eligible"]:
        if row["room"] == "VUT_FIT_Q301" or row["license"] != "CC-BY-4.0":
            raise ValueError("Radio-bearing room or unapproved BUT license")
        rows.append({**row, "id": "but_" + Path(row["filename"]).stem, "blob": row["audio_path"], "category": "indoor"})
    for receipt in map(json.loads, receipts_path.read_text().splitlines()) if receipts_path else []:
        if not receipt["approved_for_use"]:
            continue
        if license_tier(receipt["license"]) != "A":
            raise ValueError("Approved receipt has a non-A license")
        rows.append(
            {
                **receipt,
                "id": "freesound_" + receipt["id"],
                "blob": receipt["audio"]["blob"],
                "sha256": receipt["audio"]["sha256"],
            }
        )
    if fsd_manifest:
        for record in json.loads(fsd_manifest.read_text())["clips"]:
            if not record["approved_for_use"] or license_tier(record["license"]) != "A":
                raise ValueError("Unverified official FSD50K candidate")
            if hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("Official FSD50K candidate SHA256 mismatch")
            rows.append({**record, "id": "fsd50k_" + record["id"], "local_path": record["path"]})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate noise candidates")
    return rows


def compare(root, targets, candidates):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(16, 8))
    summary = {"target_count": len(targets), "candidate_count": len(candidates), "metrics": {}}
    families = sorted({row["source_family"] for row in targets})
    for axis, field in zip(axes.flat, METRICS, strict=False):
        summary["metrics"][field] = {}
        groups = [(family, [row for row in targets if row["source_family"] == family]) for family in families]
        groups.extend(
            (category, [row for row in candidates if row["category"] == category])
            for category in sorted({row["category"] for row in candidates})
        )
        for label, rows in groups:
            values = np.sort([row[field] for row in rows])
            axis.step(
                values, np.arange(1, len(values) + 1) / len(values), where="post", label=f"{label} n={len(values)}"
            )
            summary["metrics"][field][label] = {
                "mean": float(values.mean()),
                "quantiles": np.percentile(values, [5, 25, 50, 75, 95]).tolist(),
            }
        axis.set_xlabel(field)
        axis.set_ylabel("ECDF")
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].set_visible(False)
    figure.tight_layout()
    figure.savefig(root / "noise_comparison.png", dpi=160)
    plt.close(figure)
    return summary


def main():
    import blobfile as bf
    import torch
    from silero_vad import load_silero_vad

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--tut-statistics", type=Path, required=True)
    parser.add_argument("--official-paths", type=Path, required=True)
    parser.add_argument("--but-eligibility", type=Path, required=True)
    parser.add_argument("--freesound-receipts", type=Path)
    parser.add_argument("--fsd-manifest", type=Path)
    arguments = parser.parse_args()
    root = arguments.root
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_silero_vad(onnx=True)
    candidates_file = root / "candidate_statistics.json"
    if candidates_file.exists():
        candidates = json.loads(candidates_file.read_text())
    else:
        candidates = []
        for record in prepare_candidates(
            arguments.but_eligibility, arguments.freesound_receipts, arguments.fsd_manifest
        ):
            candidates.append(measure(record, root, model))
            if len(candidates) % 10 == 0:
                print(json.dumps({"candidates_measured": len(candidates)}), flush=True)
        write_json(candidates_file, candidates)
    tut = {row["uid"]: row for row in map(json.loads, arguments.tut_statistics.read_text().splitlines())}
    official_paths = json.loads(arguments.official_paths.read_text())
    meta = read_meta(arguments.meta)
    measured = {}
    for family in ("demand", "wham"):
        prefix = f"az://orngwus2cresco/data/boren/data/noise/urgent24_original_noise/{family}/members.integrity.json"
        with bf.BlobFile(prefix, "r") as stream:
            members = json.load(stream)["members"]
        wanted = {row["noise_uid"] for row in meta}
        for member in members:
            identifier = member["official_uid"]
            if identifier not in wanted:
                continue
            measured[identifier] = measure(
                {**member, "id": identifier, "source_family": family, "use": "statistics_only"},
                root / "target_only",
                model,
            )
    targets = []
    for row in meta:
        identifier = row["noise_uid"]
        if identifier in tut:
            values = {**tut[identifier], "source_family": "tut2018_eval"}
        elif identifier in measured:
            values = measured[identifier]
        else:
            if identifier not in official_paths:
                raise ValueError(f"Missing official noise: {identifier}")
            values = measure(
                {"id": identifier, "local_path": official_paths[identifier], "source_family": "other"}, root, model
            )
        targets.append({**values, "utterance_id": row["id"]})
    write_json(root / "official_statistics_weighted.json", targets)
    summary = compare(root, targets, candidates)
    summary["weighting"] = "官方每条 meta 一票，重复 noise UID 按实际使用次数计权；按来源分别展示；不读 WER。"
    summary["target_sources"] = dict(Counter(row["source_family"] for row in targets))
    summary["candidate_categories"] = dict(Counter(row["category"] for row in candidates))
    write_json(root / "noise_summary.json", summary)
    print(json.dumps({"noise_comparison_complete": True}), flush=True)


if __name__ == "__main__":
    main()
