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


def noise_source(uid):
    if uid.startswith("tut_urban_acoustic_scenes_2018_eval_"):
        return "TUT"
    if re.fullmatch(r"file\d+_.*", uid):
        return "WHAM"
    if re.fullmatch(r".+_ch\d+", uid):
        return "DEMAND"
    return uid.split("_", 1)[0]


def rir_source(uid):
    for prefix in ("RWCP", "air", "RVB2014"):
        if uid.startswith(prefix + "_"):
            return prefix
    if uid.endswith("_RIR"):
        return "MYRiAD_SAL" if uid.startswith("SAL_") else "MYRiAD_AIL"
    return uid.split("_", 1)[0]


def sample_stratified_plan(
    rows, seed, noise_uids, keep_noise_uid=False, keep_rir_uid=False, keep_bandwidth_params=False
):
    """Keep sentence group membership fixed while resampling empirical parameters."""
    rng = np.random.default_rng(seed)
    planned = [dict(row) for row in rows]
    snr_strata = defaultdict(list)
    augmentation_strata = defaultdict(list)
    noise_pools = defaultdict(list)
    rir_pools = defaultdict(set)
    for uid in sorted(noise_uids):
        noise_pools[noise_source(uid)].append(uid)
    for index, row in enumerate(rows):
        kind = augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"]
        snr_strata[snr_group(row["snr_dB"])].append(index)
        augmentation_strata[(row["fs"], kind)].append(index)
        if row["rir_uid"] != "none":
            rir_pools[rir_source(row["rir_uid"])].add(row["rir_uid"])
    for indices in snr_strata.values():
        for index, donor in zip(indices, rng.permutation(indices), strict=True):
            planned[index]["snr_dB"] = rows[donor]["snr_dB"]
            planned[index]["snr_donor_id"] = rows[donor]["id"]
    for indices in augmentation_strata.values():
        for index, donor in zip(indices, rng.permutation(indices), strict=True):
            kind = augmentation_parameters(rows[index]["augmentation"], int(rows[index]["fs"]))["kind"]
            selected = index if keep_bandwidth_params and kind == "bandwidth_limitation" else donor
            planned[index]["augmentation"] = rows[selected]["augmentation"]
            planned[index]["augmentation_donor_id"] = rows[selected]["id"]
    for original, row in zip(rows, planned, strict=True):
        candidates = noise_pools[noise_source(original["noise_uid"])]
        if not candidates or original["noise_uid"] not in noise_uids:
            raise ValueError(f"Missing noise source pool: {original['noise_uid']}")
        sampled_noise_uid = str(rng.choice(candidates))
        row["noise_uid"] = original["noise_uid"] if keep_noise_uid else sampled_noise_uid
        row["reference_rir_uid"] = original["rir_uid"]
        if original["rir_uid"] != "none":
            sampled_rir_uid = str(rng.choice(sorted(rir_pools[rir_source(original["rir_uid"])])))
            row["rir_uid"] = original["rir_uid"] if keep_rir_uid else sampled_rir_uid
        row["noise_crop_seed"] = str(int(rng.integers(0, 2**63)))
        row["variant_seed"] = str(seed)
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


def transfer_early_to_full(reference, rir, early_rir, regularization=1e-8, reference_early=None, late_gain=1.0):
    """Transfer an existing early-RIR reference to full RIR without a second convolution."""
    import scipy.fft

    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("RIR regularization must be finite and positive")
    if not np.isfinite(late_gain) or late_gain < 0:
        raise ValueError("RIR late_gain must be finite and nonnegative")
    if reference.ndim != 2 or reference.shape[0] != 1 or reference.shape[-1] == 0:
        raise ValueError("Reference must be a nonempty mono waveform")
    if rir.ndim != 2 or rir.shape[0] != 1 or rir.shape != early_rir.shape or rir.shape[-1] == 0:
        raise ValueError("Full and early RIR must be matching nonempty mono waveforms")
    original_early = early_rir if reference_early is None else reference_early
    if original_early.ndim != 2 or original_early.shape[0] != 1 or original_early.size == 0:
        raise ValueError("Original early RIR must be a nonempty mono waveform")
    if not all(np.isfinite(waveform).all() for waveform in (reference, rir, early_rir, original_early)):
        raise ValueError("Reference and RIR must be finite")
    early_energy = float(np.sum(early_rir**2))
    original_energy = float(np.sum(original_early**2))
    if early_energy <= 0 or original_energy <= 0:
        raise ValueError("Early RIR must be nonzero")
    late_rir = rir - early_rir
    effective_rir = rir if late_gain == 1 else early_rir + late_gain * late_rir
    width = max(rir.shape[-1], original_early.shape[-1])
    difference = np.pad(effective_rir, ((0, 0), (0, width - rir.shape[-1]))) - np.pad(
        original_early, ((0, 0), (0, width - original_early.shape[-1]))
    )
    fft_length = scipy.fft.next_fast_len(reference.shape[-1] + 4 * width)
    observed = scipy.fft.rfft(reference[0], fft_length)
    early_spectrum = scipy.fft.rfft(original_early[0], fft_length)
    late_spectrum = scipy.fft.rfft(difference[0], fft_length)
    power = np.abs(early_spectrum) ** 2
    transfer = early_spectrum.conj() * late_spectrum / (power + regularization * power.max())
    tail = scipy.fft.irfft(observed * transfer, fft_length)[: reference.shape[-1]]
    return reference + tail[None], {
        "policy": "original-transfer",
        "regularization": regularization,
        "fft_length": fft_length,
        "late_to_early_energy": late_gain**2 * float(np.sum(late_rir**2)) / early_energy,
        "max_transfer_gain": float(np.max(np.abs(1 + transfer))),
        "late_gain": late_gain,
        "reference_early_energy": original_energy,
        "exchanges_rir": reference_early is not None,
    }


def transfer_direct_peak(reference, rir, early_rir, reference_early):
    """Approximate the original early inverse by its signed direct-path impulse."""
    import scipy.signal

    if any(
        waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.size == 0 or not np.isfinite(waveform).all()
        for waveform in (reference, rir, early_rir, reference_early)
    ):
        raise ValueError("Direct-peak transfer requires finite nonempty mono waveforms")
    if rir.shape != early_rir.shape or np.sum(early_rir**2) <= 0:
        raise ValueError("Full and early RIR must match and early must be nonzero")
    peak_index = int(np.argmax(np.abs(reference_early)))
    peak = float(reference_early[0, peak_index])
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Reference early RIR must have a finite nonzero peak")
    recovered = np.zeros_like(reference)
    if peak_index < reference.shape[-1]:
        recovered[:, : reference.shape[-1] - peak_index] = reference[:, peak_index:] / peak
    width = max(rir.shape[-1], reference_early.shape[-1])
    original = np.pad(reference_early, ((0, 0), (0, width - reference_early.shape[-1])))

    def replace_response(response):
        response = np.pad(response, ((0, 0), (0, width - response.shape[-1])))
        correction = scipy.signal.convolve(recovered, response - original, mode="full")
        return reference + correction[:, : reference.shape[-1]]

    return (
        replace_response(rir),
        replace_response(early_rir),
        {
            "policy": "direct-peak-approximate-inverse",
            "original_peak_index": peak_index,
            "original_peak_amplitude": peak,
            "late_gain": 1.0,
            "late_to_early_energy": float(np.sum((rir - early_rir) ** 2) / np.sum(early_rir**2)),
            "warning": "Early reference is not dry; direct-peak inverse ignores its early reflections",
        },
    )


def render_reference(
    official,
    info,
    source,
    noise_path,
    rir_path=None,
    late_gain=1.0,
    rir_policy="substitute-late",
    rir_regularization=1e-8,
    reference_rir_path=None,
):
    sample_rate = int(info["fs"])
    reference = official.read_audio(source, force_1ch=True, fs=sample_rate)[0]
    noisy = reference
    rir_audit = None
    if rir_path:
        rir = official.read_audio(rir_path, force_1ch=True, fs=sample_rate)[0]
        if rir_policy == "original-transfer":
            early = official.estimate_early_rir(rir, fs=sample_rate)
            if reference_rir_path and reference_rir_path != rir_path:
                original = official.read_audio(reference_rir_path, force_1ch=True, fs=sample_rate)[0]
                original_early = official.estimate_early_rir(original, fs=sample_rate)
                noisy, rir_audit = transfer_early_to_full(
                    reference, rir, early, rir_regularization, original_early, late_gain=late_gain
                )
                reference, _ = transfer_early_to_full(reference, early, early, rir_regularization, original_early)
            else:
                noisy, rir_audit = transfer_early_to_full(
                    reference, rir, early, rir_regularization, late_gain=late_gain
                )
        elif rir_policy == "direct-peak":
            original = official.read_audio(reference_rir_path or rir_path, force_1ch=True, fs=sample_rate)[0]
            original_early = official.estimate_early_rir(original, fs=sample_rate)
            early = official.estimate_early_rir(rir, fs=sample_rate)
            noisy, reference, rir_audit = transfer_direct_peak(reference, rir, early, original_early)
        elif rir_policy == "substitute-late":
            noisy, rir_audit = substitute_late_rir(reference, rir, sample_rate, late_gain)
        else:
            raise ValueError(f"Unsupported RIR policy: {rir_policy}")
    noise = official.read_audio(noise_path, force_1ch=True, fs=sample_rate)[0]
    rng = np.random.default_rng(int(info.get("noise_crop_seed", info["id"].split("_")[-1])))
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
    selected = (
        sample_stratified_plan(
            rows, args.seed, noise, args.keep_noise_uid, args.keep_rir_uid, args.keep_bandwidth_params
        )
        if args.sampling == "stratified" and not args.official_param
        else sample_plan(rows, args.seed, args.speech_kind, args.official_param)
    )
    if args.limit:
        selected = selected[: args.limit]
    missing_noise = sorted({row["noise_uid"] for row in selected} - noise.keys())
    missing_rir = sorted({row["rir_uid"] for row in selected if row["rir_uid"] != "none"} - rirs.keys())
    missing_speech = sorted({row["speech_uid"] for row in selected} - speech.keys())
    missing_rir.extend(
        sorted(
            {row["reference_rir_uid"] for row in selected if row.get("reference_rir_uid", "none") != "none"}
            - rirs.keys()
        )
    )
    requires_rir = args.speech_kind == "dry" or args.reference_rir_policy in (
        "substitute-late",
        "original-transfer",
        "direct-peak",
    )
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
        "sampling": args.sampling,
        "keep_noise_uid": args.keep_noise_uid,
        "keep_rir_uid": args.keep_rir_uid,
        "keep_bandwidth_params": args.keep_bandwidth_params,
        "speech_kind": args.speech_kind,
        "reference_rir_policy": args.reference_rir_policy,
        "rir_regularization": args.rir_regularization,
        "source_provenance": json.loads(Path(args.source_provenance).read_text()) if args.source_provenance else None,
        "rir_source_provenance": (
            json.loads(Path(args.rir_source_provenance).read_text()) if args.rir_source_provenance else None
        ),
        "bit_exact_claim": False,
        "reference_warning": (
            "Reference already contains early RIR; original-transfer uses regularized early-to-full transfer; "
            "substitute-late is approximate; neither guarantees byte-identical upstream assets or dry recovery"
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
                if args.reference_rir_policy in ("substitute-late", "original-transfer", "direct-peak")
                and row["rir_uid"] != "none"
                else None
            )
            rir_audit = render_reference(
                official,
                info,
                str(source),
                noise[row["noise_uid"]][1],
                rir_path,
                args.late_gain,
                args.reference_rir_policy,
                args.rir_regularization,
                rirs[row.get("reference_rir_uid", row["rir_uid"])][1] if rir_path else None,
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
    simulate.add_argument("--sampling", choices=("tuple", "stratified"), default="tuple")
    simulate.add_argument("--keep-noise-uid", action="store_true")
    simulate.add_argument("--keep-rir-uid", action="store_true")
    simulate.add_argument("--keep-bandwidth-params", action="store_true")
    simulate.add_argument("--clean-manifest", required=True)
    simulate.add_argument("--clean-root")
    simulate.add_argument("--speech-scp")
    simulate.add_argument("--noise-scp", required=True)
    simulate.add_argument("--rir-scp")
    simulate.add_argument("--official-checkout", required=True)
    simulate.add_argument(
        "--reference-rir-policy", choices=("preserve", "substitute-late", "original-transfer", "direct-peak")
    )
    simulate.add_argument("--late-gain", type=float, default=1.0)
    simulate.add_argument("--rir-regularization", type=float, default=1e-8)
    simulate.add_argument("--source-provenance")
    simulate.add_argument("--rir-source-provenance")
    simulate.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "render":
        if (
            args.sampling == "stratified"
            and not args.official_param
            and (
                args.speech_kind != "reference" or args.reference_rir_policy not in ("original-transfer", "direct-peak")
            )
        ):
            parser.error(
                "Stratified RIR exchange requires reference mode with original-transfer or direct-peak transfer"
            )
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
