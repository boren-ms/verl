"""Plan empirical URGENT test variants and replay the pinned upstream simulator."""

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OFFICIAL_COMMIT = "9f16cef8aed4effc948c22f53598648074ac1d63"
PARAMETER_FIELDS = ("noise_uid", "snr_dB", "rir_uid", "augmentation")


def read_meta(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    identifiers = [row["id"] for row in rows]
    if not rows or len(set(identifiers)) != len(identifiers):
        raise ValueError("meta must contain nonempty, unique ids")
    for row in rows:
        if not re.fullmatch(r"fileid_\d+", row["id"]):
            raise ValueError(f"Unsupported official id: {row['id']}")
        if int(row["fs"]) <= 0 or int(row["length"]) <= 0 or not np.isfinite(float(row["snr_dB"])):
            raise ValueError(f"Invalid numeric metadata: {row['id']}")
        augmentation_parameters(row["augmentation"], int(row["fs"]))
    return rows


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def augmentation_parameters(value, sample_rate):
    if value == "none":
        return {"kind": "none"}
    bandwidth = re.fullmatch(r"bandwidth_limitation-(kaiser_best|kaiser_fast|scipy|polyphase)->(\d+)", value)
    if bandwidth:
        method, low_rate = bandwidth.groups()
        if not 0 < int(low_rate) < sample_rate:
            raise ValueError(f"Invalid bandwidth: {value}, fs={sample_rate}")
        return {"kind": "bandwidth_limitation", "method": method, "low_fs": int(low_rate)}
    clipping = re.fullmatch(r"clipping\(min=([^,]+),max=([^)]+)\)", value)
    if clipping:
        lower, upper = map(float, clipping.groups())
        if not 0 <= lower < upper <= 1:
            raise ValueError(f"Invalid quantiles: {value}")
        return {"kind": "clipping", "lower": lower, "upper": upper}
    raise ValueError(f"Unsupported augmentation: {value}")


def snr_group(value):
    value = float(value)
    for lower, upper in ((-5, 0), (0, 5), (5, 10), (10, 15), (15, 20)):
        if lower <= value < upper or (upper == 20 and value == 20):
            return f"[{lower},{upper}{']' if upper == 20 else ')'}"
    return "outside_test_range"


def groups_for(row):
    augmentation = augmentation_parameters(row["augmentation"], int(row["fs"]))
    noise_family = "tut2018_eval" if row["noise_uid"].startswith("tut_urban_acoustic_scenes_2018_eval_") else "non_tut"
    groups = [
        "overall",
        f"augmentation/{augmentation['kind']}",
        f"fs/{row['fs']}",
        f"snr/{snr_group(row['snr_dB'])}",
        f"rir/{'absent' if row['rir_uid'] == 'none' else 'present'}",
        f"noise_family/{noise_family}",
    ]
    if augmentation["kind"] == "bandwidth_limitation":
        groups.extend((f"bandwidth_fs/{augmentation['low_fs']}", f"bandwidth_method/{augmentation['method']}"))
    return groups


def summarize(rows):
    counts = Counter(group for row in rows for group in groups_for(row))
    snrs = np.array([float(row["snr_dB"]) for row in rows])
    clipping = [
        augmentation_parameters(row["augmentation"], int(row["fs"]))
        for row in rows
        if row["augmentation"].startswith("clipping")
    ]
    return {
        "count": len(rows),
        "groups": dict(sorted(counts.items())),
        "snr": {"min": float(snrs.min()), "max": float(snrs.max()), "mean": float(snrs.mean())},
        "clipping": {
            name: {"min": min(item[name] for item in clipping), "max": max(item[name] for item in clipping)}
            for name in ("lower", "upper")
        }
        if clipping
        else {},
        "noise_uids": len({row["noise_uid"] for row in rows}),
        "codecs": [],
        "packet_loss": False,
    }


def sample_plan(rows, seed, speech_kind="dry", official_param=False):
    """Permute complete parameter tuples within compatible reference strata."""
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for index, row in enumerate(rows):
        key = (row["fs"], row["rir_uid"] if speech_kind == "reference" else None)
        strata[key].append(index)
    planned = [dict(row) for row in rows]
    for key in sorted(strata):
        indices = strata[key]
        donors = indices if official_param else rng.permutation(indices).tolist()
        for index, donor_index in zip(indices, donors, strict=True):
            for field in PARAMETER_FIELDS:
                planned[index][field] = rows[donor_index][field]
            planned[index]["parameter_donor_id"] = rows[donor_index]["id"]
            planned[index]["variant_seed"] = str(seed)
    return planned


def write_meta(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            quotechar=None,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_scp(path):
    entries = {}
    if path:
        with Path(path).open() as stream:
            for line in stream:
                uid, rate, filename = line.rstrip().split(maxsplit=2)
                if uid in entries or not Path(filename).is_file() or int(rate) <= 0:
                    raise ValueError(f"Invalid/duplicate SCP entry: {line.rstrip()}")
                entries[uid] = (int(rate), filename)
    return entries


def load_official(checkout):
    checkout = Path(checkout).resolve()
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if commit != OFFICIAL_COMMIT or dirty:
        raise ValueError(f"Require clean upstream checkout at {OFFICIAL_COMMIT}, found {commit}")
    simulation = checkout / "simulation"
    sys.path.insert(0, str(simulation))
    try:
        spec = importlib.util.spec_from_file_location(
            "urgent24_upstream_simulation", simulation / "simulate_data_from_param.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def substitute_late_rir(reference, rir, sample_rate, gain=1.0):
    """Approximate missing late energy without convolving the existing direct path twice."""
    import scipy.signal

    absolute = np.abs(rir[0])
    if not absolute.max() > 0:
        raise ValueError("Substitute RIR is silent")
    onset = int(np.flatnonzero(absolute > absolute.max() * 0.1)[0])
    aligned = rir[:, onset:].copy()
    early_end = min(aligned.shape[-1], int(0.05 * sample_rate))
    early_energy = float(np.sum(aligned[:, :early_end] ** 2))
    if early_energy <= 0 or early_end == aligned.shape[-1]:
        raise ValueError("Substitute RIR must contain nonzero early and late parts")
    late = aligned.copy()
    late[:, :early_end] = 0
    late_energy = float(np.sum(late**2))
    if late_energy <= 0:
        raise ValueError("Substitute RIR has no late energy after 50 ms")
    kernel = gain * late / np.sqrt(early_energy)
    tail = scipy.signal.convolve(reference, kernel, mode="full")[:, : reference.shape[-1]]
    return reference + tail, {
        "onset_samples_removed": onset,
        "early_samples": early_end,
        "late_to_early_energy": late_energy / early_energy,
        "late_gain": gain,
    }


def render_reference(official, info, source, noise_path, rir_path=None, late_gain=1.0):
    sample_rate = int(info["fs"])
    reference = official.read_audio(source, force_1ch=True, fs=sample_rate)[0]
    noisy = reference
    rir_audit = None
    if rir_path:
        rir = official.read_audio(rir_path, force_1ch=True, fs=sample_rate)[0]
        noisy, rir_audit = substitute_late_rir(reference, rir, sample_rate, late_gain)
    noise = official.read_audio(noise_path, force_1ch=True, fs=sample_rate)[0]
    rng = np.random.default_rng(int(info["id"].split("_")[-1]))
    noisy, noise = official.mix_noise(noisy, noise, snr=float(info["snr_dB"]), rng=rng)
    parameters = augmentation_parameters(info["augmentation"], sample_rate)
    if parameters["kind"] == "bandwidth_limitation":
        noisy = official.bandwidth_limitation(noisy, sample_rate, parameters["low_fs"], parameters["method"])
    elif parameters["kind"] == "clipping":
        noisy = official.clipping(noisy, parameters["lower"], parameters["upper"])
    scale = 0.9 / max(np.max(np.abs(noisy)), np.max(np.abs(reference)), np.max(np.abs(noise)))
    official.save_audio(reference * scale, info["clean_path"], sample_rate)
    official.save_audio(noisy * scale, info["noisy_path"], sample_rate)
    return rir_audit


def render(args):
    import soundfile as sf

    rows = read_meta(args.meta)
    clean = [json.loads(line) for line in Path(args.clean_manifest).read_text().splitlines() if line.strip()]
    clean_by_id = {row["id"]: row for row in clean}
    if len(clean_by_id) != len(clean) or set(clean_by_id) != {row["id"] for row in rows}:
        raise ValueError("Clean manifest must match all meta ids exactly once")
    speech = read_scp(args.speech_scp)
    noise = read_scp(args.noise_scp)
    rirs = read_scp(args.rir_scp)
    if args.speech_kind == "dry" and not speech:
        raise ValueError("Dry replay requires --speech-scp; official clean references are NOT dry speech")
    if args.speech_kind == "reference" and args.reference_rir_policy is None:
        raise ValueError("Reference replay requires an explicit --reference-rir-policy (approximate, not exact)")
    selected = sample_plan(rows, args.seed, args.speech_kind, args.official_param)
    if args.limit:
        selected = selected[: args.limit]
    missing_noise = sorted({row["noise_uid"] for row in selected} - noise.keys())
    missing_rir = sorted({row["rir_uid"] for row in selected if row["rir_uid"] != "none"} - rirs.keys())
    missing_speech = sorted({row["speech_uid"] for row in selected} - speech.keys())
    requires_rir = args.speech_kind == "dry" or args.reference_rir_policy == "substitute-late"
    if missing_noise or (requires_rir and missing_rir) or (args.speech_kind == "dry" and missing_speech):
        raise ValueError(
            f"Missing source UIDs: noise={missing_noise[:12]}, RIR={missing_rir[:12]}, speech={missing_speech[:12]}"
        )
    destination = Path(args.output).resolve()
    if destination.exists():
        raise ValueError(f"Refuse to overwrite existing variant directory: {destination}")
    official = load_official(args.official_checkout)
    destination.mkdir(parents=True)
    for directory in ("noisy", "clean"):
        (destination / directory).mkdir()
    audit = {
        "official_commit": OFFICIAL_COMMIT,
        "meta_sha256": hashlib.sha256(Path(args.meta).read_bytes()).hexdigest(),
        "seed": args.seed,
        "official_param": args.official_param,
        "speech_kind": args.speech_kind,
        "reference_rir_policy": args.reference_rir_policy,
        "source_provenance": json.loads(Path(args.source_provenance).read_text()) if args.source_provenance else None,
        "bit_exact_claim": False,
        "reference_warning": (
            "Reference already contains early RIR; substitute late-RIR is approximate and not deconvolved dry speech"
        )
        if args.speech_kind == "reference"
        else None,
        "parameters": summarize(selected),
        "status": "running",
        "completed": 0,
    }
    write_meta(destination / "meta.tsv", selected)
    write_json(destination / "audit.json", audit)
    outputs = []
    for row in selected:
        info = dict(row)
        clean_row = clean_by_id[row["id"]]
        if args.speech_kind == "reference":
            member = clean_row.get("audio_zip_member")
            if not member or not args.clean_root:
                raise ValueError("Reference replay requires extracted clean ZIP via --clean-root and audio_zip_member")
            source = (Path(args.clean_root) / member).resolve()
            if not source.is_relative_to(Path(args.clean_root).resolve()):
                raise ValueError(f"Unsafe ZIP member: {member}")
            source_info = sf.info(source)
            if source_info.samplerate != int(row["fs"]) or source_info.frames != int(row["length"]):
                raise ValueError(f"Reference fs/length differs from official meta: {row['id']}")
            speech_paths = {row["speech_uid"]: str(source)}
        else:
            speech_paths = {uid: value[1] for uid, value in speech.items()}
        info["noisy_path"] = str(destination / "noisy" / f"{row['id']}.wav")
        info["clean_path"] = str(destination / "clean" / f"{row['id']}.wav")
        rir_audit = None
        if args.speech_kind == "reference":
            rir_path = (
                rirs[row["rir_uid"]][1]
                if args.reference_rir_policy == "substitute-late" and row["rir_uid"] != "none"
                else None
            )
            rir_audit = render_reference(
                official, info, str(source), noise[row["noise_uid"]][1], rir_path, args.late_gain
            )
        else:
            official.process_one_sample(
                info,
                speech_dic=speech_paths,
                noise_dic={uid: value[1] for uid, value in noise.items()},
                rir_dic={uid: value[1] for uid, value in rirs.items()},
            )
        output_info = sf.info(info["noisy_path"])
        if output_info.samplerate != int(row["fs"]) or output_info.frames != int(row["length"]):
            raise ValueError(f"Rendered output fs/length mismatch: {row['id']}")
        output = {
            key: value
            for key, value in clean_row.items()
            if key not in ("audio_path", "audio_zip_member", "original_audio_path")
        }
        output.update(
            audio_path=info["noisy_path"],
            snr_db=float(row["snr_dB"]),
            urgent24_parameters=row,
            urgent24_rir_audit=rir_audit,
        )
        outputs.append(output)
        audit["completed"] += 1
    with (destination / "data.jsonl").open("w") as stream:
        for row in outputs:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit["status"] = "complete"
    write_json(destination / "audit.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--meta", required=True)
    plan.add_argument("--output", required=True)
    plan.add_argument("--seed", type=int, required=True)
    plan.add_argument("--speech-kind", choices=("dry", "reference"), default="reference")
    plan.add_argument("--official-param", action="store_true")
    simulate = subparsers.add_parser("render")
    simulate.add_argument("--meta", required=True)
    simulate.add_argument("--output", required=True)
    simulate.add_argument("--seed", type=int, required=True)
    simulate.add_argument("--speech-kind", choices=("dry", "reference"), required=True)
    simulate.add_argument("--official-param", action="store_true")
    simulate.add_argument("--clean-manifest", required=True)
    simulate.add_argument("--clean-root")
    simulate.add_argument("--speech-scp")
    simulate.add_argument("--noise-scp", required=True)
    simulate.add_argument("--rir-scp")
    simulate.add_argument("--official-checkout", required=True)
    simulate.add_argument("--reference-rir-policy", choices=("preserve", "substitute-late"))
    simulate.add_argument("--late-gain", type=float, default=1.0)
    simulate.add_argument("--source-provenance")
    simulate.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "render":
        if args.limit is not None and args.limit <= 0:
            parser.error("--limit must be positive")
        if not np.isfinite(args.late_gain) or args.late_gain < 0:
            parser.error("--late-gain must be nonnegative and finite")
        render(args)
    else:
        rows = read_meta(args.meta)
        planned = sample_plan(rows, args.seed, args.speech_kind, args.official_param)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        write_meta(output / "meta.tsv", planned)
        write_json(
            output / "distribution.json",
            {"original": summarize(rows), "sampled": summarize(planned), "seed": args.seed},
        )


if __name__ == "__main__":
    main()
