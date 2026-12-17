"""Run bounded CPU-only RIR measurement and synthetic candidate preparation."""

import argparse
import concurrent.futures
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from recipe.phimm.tools.urgent24_commercial_signal import match_rir_distribution, rir_statistics
from recipe.phimm.tools.urgent24_simulate import write_json


def prepare_official(root, provenance):
    import blobfile as bf

    archive_paths = {}
    for archive in provenance["archives"]:
        target = root / "target_only" / archive["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            bf.copy(archive["destination"], str(target))
        if hashlib.sha256(target.read_bytes()).hexdigest() != archive["sha256"]:
            raise ValueError("Official RIR archive digest mismatch")
        archive_paths["myriad"] = target
    rows = []
    for source in provenance["sources"]:
        target = root / "target_only" / (source["official_uid"] + ".wav")
        if not target.exists():
            if source["archive_source"] == "myriad":
                with zipfile.ZipFile(archive_paths["myriad"]) as archive:
                    target.write_bytes(archive.read(source["archive_member"]))
            else:
                bf.copy(source["blob"], str(target))
        if hashlib.sha256(target.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Official RIR member digest mismatch")
        rows.append({**source, "id": source["official_uid"], "local_path": str(target), "use": "statistics_only"})
    if len(rows) != 174:
        raise ValueError(f"Expected 174 official RIRs, got {len(rows)}")
    return rows


def measure(record):
    import soundfile as sf

    audio, sample_rate = sf.read(record["local_path"], always_2d=True)
    return {**record, **rir_statistics(audio[:, 0], sample_rate), "channel": 0, "native_channels": audio.shape[1]}


def prepare_but(root, manifest):
    import blobfile as bf

    def prepare(record):
        if record["license"] != "CC-BY-4.0":
            raise ValueError("Unapproved BUT license")
        target = root / "but" / record["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            bf.copy(record["audio_path"], str(target))
        if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("BUT RIR member digest mismatch")
        return measure({**record, "id": "but_" + target.stem, "local_path": str(target), "source": "BUT"})

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        rows = list(executor.map(prepare, manifest))
    return rows


def synthesize(root, targets, count, seed):
    import pyroomacoustics as pra
    import soundfile as sf

    randomizer = np.random.default_rng(seed)
    rows = []
    target_rt60 = np.array([row["rt60_t20_s"] for row in targets if row["rt60_t20_s"] is not None])
    for index in range(count):
        target = root / "synthetic" / f"shoebox_v2_{seed}_{index:04}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        strata_count = (count + 2) // 3
        desired_rt60 = float(np.quantile(target_rt60, (index // 3 + 0.5) / strata_count))
        dimensions = randomizer.uniform([3.0, 3.0, 2.4], [12.0, 10.0, 5.0])
        for _attempt in range(10):
            try:
                absorption, requested_order = pra.inverse_sabine(max(desired_rt60, 0.08), dimensions)
                break
            except ValueError:
                dimensions *= 0.8
        else:
            raise ValueError(f"Cannot realize requested RT60: {desired_rt60}")
        dimensions *= max(1.0, requested_order / 63)
        absorption, requested_order = pra.inverse_sabine(max(desired_rt60, 0.08), dimensions)
        source = dimensions * randomizer.uniform(0.35, 0.65, size=3)
        direction = randomizer.standard_normal(3)
        direction /= np.linalg.norm(direction)
        distance = (0.2, 0.8, 3.0)[index % 3] * randomizer.uniform(0.7, 1.4)
        microphone = np.clip(source + direction * distance, dimensions * 0.1, dimensions * 0.9)
        maximum_order = min(requested_order, 64)
        room = pra.ShoeBox(dimensions, fs=16000, materials=pra.Material(absorption), max_order=maximum_order)
        room.add_source(source)
        room.add_microphone(microphone)
        room.compute_rir()
        response = np.asarray(room.rir[0][0], dtype=np.float64)
        response /= max(float(np.max(np.abs(response))), 1e-30)
        sf.write(target, response, 16000, subtype="FLOAT")
        rows.append(
            measure(
                {
                    "id": target.stem,
                    "local_path": str(target),
                    "source": "pyroomacoustics",
                    "license": "MIT_generator_original_synthetic_audio",
                    "generator_version": pra.__version__,
                    "dimensions_m": dimensions.tolist(),
                    "source_m": source.tolist(),
                    "microphone_m": microphone.tolist(),
                    "distance_m": float(np.linalg.norm(microphone - source)),
                    "geometry_protocol": "v2_rt_quantile_x_three_distance_strata_order_complete",
                    "absorption": float(absorption),
                    "requested_order": int(requested_order),
                    "max_order": int(maximum_order),
                    "requested_rt60_s": desired_rt60,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
        )
        if (index + 1) % 8 == 0:
            print(json.dumps({"synthetic_complete": index + 1}), flush=True)
    return rows


def plot_comparison(root, targets, candidates, matching):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    lookup = {row["id"]: row for row in candidates}
    selected = [lookup[row["candidate_id"]] for row in matching["assignments"]]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    summaries = {}
    for axis, field in zip(axes, matching["fields"], strict=True):
        summaries[field] = {}
        for label, rows in (
            ("Official 174 (target only)", targets),
            ("A candidates", candidates),
            ("Matched A", selected),
        ):
            values = np.sort([row[field] for row in rows if row[field] is not None and np.isfinite(row[field])])
            axis.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=label)
            summaries[field][label] = dict(
                zip(
                    ("p05", "p25", "p50", "p75", "p95"),
                    np.percentile(values, [5, 25, 50, 75, 95]).tolist(),
                    strict=True,
                )
            )
        axis.set_xlabel(field)
        axis.set_ylabel("ECDF")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(root / "rir_comparison.png", dpi=160)
    plt.close(figure)
    counts = Counter(row["id"] for row in selected)
    return {
        "quantiles": summaries,
        "selected_sources": dict(Counter(row["source"] for row in selected)),
        "unique_selected": len(counts),
        "largest_reuse_count": max(counts.values()),
        "target_potentially_truncated": sum(row["potentially_truncated"] for row in targets),
        "selected_potentially_truncated": sum(row["potentially_truncated"] for row in selected),
        "target_low_t20_fit_quality": sum(
            row["t20_fit_r_squared"] is None or row["t20_fit_r_squared"] < 0.9 for row in targets
        ),
        "protocol": "channel0; onset amplitude >=10% peak; T20 extrapolated RT60; peak +/-2.5ms DRR; onset+50ms C50",
    }


def archive_matching(root, candidates, matching, prefix):
    import blobfile as bf

    if not prefix.startswith("az://"):
        raise ValueError("Expected an authorized Azure archive prefix")
    lookup = {row["id"]: row for row in candidates}
    selected = sorted({row["candidate_id"] for row in matching["assignments"]})
    archived = {}
    for identifier in selected:
        record = lookup[identifier]
        if record["source"] == "pyroomacoustics":
            source = prefix.rstrip("/") + f"/rirs/{identifier}.wav"
            bf.copy(record["local_path"], source, overwrite=True)
        else:
            source = record["audio_path"]
        archived[identifier] = {"blob": source, "sha256": record["sha256"], "license": record["license"]}
    configuration = {
        "status": "signal_only_not_dev_calibrated_not_WER_validated",
        "selection": matching,
        "assets": archived,
        "official_rir_use": "statistics_only_never_a_replacement_asset",
    }
    filename = root / "rir_signal_configuration.json"
    write_json(filename, configuration)
    bf.copy(str(filename), prefix.rstrip("/") + "/rir_signal_configuration.json", overwrite=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--official-provenance", type=Path, required=True)
    parser.add_argument("--but-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-count", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--archive-prefix")
    arguments = parser.parse_args()
    root = arguments.root
    root.mkdir(parents=True, exist_ok=True)
    target_file = root / "official_statistics.json"
    if target_file.exists():
        targets = json.loads(target_file.read_text())
    else:
        provenance = json.loads(arguments.official_provenance.read_text())
        targets = [measure(record) for record in prepare_official(root, provenance)]
        write_json(target_file, targets)
    print(json.dumps({"official_measured": len(targets)}), flush=True)
    candidate_file = root / "but_statistics.json"
    if candidate_file.exists():
        candidates = json.loads(candidate_file.read_text())
    else:
        manifest = [json.loads(line) for line in arguments.but_manifest.read_text().splitlines() if line]
        candidates = prepare_but(root, manifest)
        write_json(candidate_file, candidates)
    print(json.dumps({"but_measured": len(candidates)}), flush=True)
    candidates = [row for row in candidates if row["room"] != "VUT_FIT_Q301"]
    synthetic = synthesize(root, targets, arguments.synthetic_count, arguments.seed)
    write_json(root / "synthetic_statistics.json", synthetic)
    candidates.extend(synthetic)
    matching = match_rir_distribution(targets, candidates)
    write_json(root / "rir_matching.json", matching)
    write_json(root / "rir_summary.json", plot_comparison(root, targets, candidates, matching))
    if arguments.archive_prefix:
        archive_matching(root, candidates, matching, arguments.archive_prefix)
    print(json.dumps({"rir_matching_complete": True}), flush=True)


if __name__ == "__main__":
    main()
