"""对任意干声 JSONL 复用 URGENT24 经验联合分布及冻结的可商用素材。"""

import argparse
import hashlib
import io
import json
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, load_official, read_meta, write_json


def keyed_rng(seed, identifier, purpose):
    # 与输入顺序和分片无关，训练集可分批生成。
    digest = hashlib.sha256(f"ls-urgent-v1:{seed}:{identifier}:{purpose}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def effective_augmentation(donor, sample_rate):
    parameters = augmentation_parameters(donor["augmentation"], int(donor["fs"]))
    if parameters["kind"] == "bandwidth_limitation" and parameters["low_fs"] >= sample_rate:
        return {"kind": "none"}
    return parameters


def make_plan(samples, donors, selection, candidates, rir_paths, families, freeze, seed):
    selected = {row["official_uid"]: row for row in selection}
    candidate_by_id = {row["id"]: row for row in candidates}
    plans = []
    seen = set()
    for sample in samples:
        identifier = str(sample["id"])
        if identifier in seen:
            raise ValueError(f"重复 id: {identifier}")
        seen.add(identifier)
        donor = donors[int(keyed_rng(seed, identifier, "donor").integers(len(donors)))]
        noise = selected[donor["noise_uid"]]
        candidate = candidate_by_id[noise["candidate_id"]]
        family = families[donor["noise_uid"]]
        rate = min(16000, int(sample.get("sampling_rate", 16000)))
        augmentation = effective_augmentation(donor, rate)
        plans.append(
            {
                "id": identifier,
                "donor_id": donor["id"],
                "donor_fs": int(donor["fs"]),
                "fs": rate,
                "donor_augmentation": donor["augmentation"],
                "augmentation": augmentation,
                "noise_uid": donor["noise_uid"],
                "candidate_id": noise["candidate_id"],
                "noise_category": noise["category"],
                "noise_family": family,
                "noise_path": candidate["local_path"],
                "rir_uid": donor["rir_uid"],
                "rir_path": None if donor["rir_uid"] == "none" else rir_paths[donor["rir_uid"]],
                "snr_dB_original": float(donor["snr_dB"]),
                "snr_dB": float(donor["snr_dB"]) + float(freeze["offsets"][family]),
            }
        )
    return plans


@lru_cache(maxsize=32)
def read_asset(path, rate):
    import librosa
    import soundfile as sf

    audio, original_rate = sf.read(path, always_2d=True)
    audio = audio[:, :1].T
    if rate != original_rate:
        audio = librosa.resample(audio, orig_sr=original_rate, target_sr=rate, res_type="soxr_hq")
    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError(f"无效或静音素材: {path}")
    return audio


def read_source(path, audio_root=None):
    import blobfile as bf
    import soundfile as sf

    from verl.audio_zip import split_zip_audio_source

    reference = split_zip_audio_source(path)
    if reference:
        archive, offset, size = reference
        if audio_root:
            archive = str(Path(audio_root) / Path(archive).name)
        with bf.BlobFile(archive, "rb") as stream:
            stream.seek(offset)
            content = stream.read(size)
        if len(content) != size:
            raise EOFError(path)
        return sf.read(io.BytesIO(content), always_2d=True)
    if audio_root and not Path(path).is_absolute() and not path.startswith("az://"):
        path = str(Path(audio_root) / path)
    with bf.BlobFile(path, "rb") as stream:
        return sf.read(io.BytesIO(stream.read()), always_2d=True)


def signal_statistics(audio, rate):
    from scipy import signal

    audio = np.asarray(audio).reshape(-1)
    frequencies, power = signal.welch(audio, fs=rate, nperseg=min(512, len(audio)))
    total = max(float(power.sum()), 1e-30)
    return {
        "rms": float(np.sqrt(np.mean(audio**2))),
        "peak": float(np.max(np.abs(audio))),
        "crest_db": float(20 * np.log10(max(np.max(np.abs(audio)), 1e-30) / max(np.sqrt(np.mean(audio**2)), 1e-30))),
        "rolloff95_hz": float(frequencies[min(np.searchsorted(np.cumsum(power), 0.95 * total), len(power) - 1)]),
        "above4k_power_fraction": float(power[frequencies >= 4000].sum() / total),
    }


def render_dry(official, speech, plan, seed, late_gain=1.0):
    if speech.ndim != 2 or speech.shape[0] != 1 or not np.isfinite(speech).all() or not np.any(speech):
        raise ValueError("输入必须为有限、非静音的单声道干声")
    rate = plan["fs"]
    if plan["rir_path"]:
        rir = read_asset(plan["rir_path"], rate)
        early = official.estimate_early_rir(rir, fs=rate)
        # LS 为干声：直接卷积，不求逆；early reference 只作诊断。
        reference = official.add_reverberation(speech, early)
        noisy = official.add_reverberation(speech, early + late_gain * (rir - early))
    else:
        reference = speech.copy()
        noisy = speech.copy()
    noisy, noise = official.mix_noise(
        noisy,
        read_asset(plan["noise_path"], rate),
        snr=plan["snr_dB"],
        rng=keyed_rng(seed, plan["id"], "noise-offset"),
    )
    parameters = plan["augmentation"]
    if parameters["kind"] == "bandwidth_limitation":
        noisy = official.bandwidth_limitation(noisy, rate, parameters["low_fs"], parameters["method"])
    elif parameters["kind"] == "clipping":
        noisy = official.clipping(noisy, parameters["lower"], parameters["upper"])
    scale = 0.9 / max(float(np.max(np.abs(value))) for value in (noisy, reference, noise))
    return noisy * scale, reference * scale, scale


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--material-root", type=Path, required=True)
    parser.add_argument("--noise-selection", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--official-checkout", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reference-count", type=int, default=12, help="诊断reference条数；训练数据用0")
    args = parser.parse_args()
    if args.reference_count < 0:
        raise ValueError("reference-count不能为负")
    started = time.monotonic()
    cpu_started = time.process_time()
    samples = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("空 manifest")
    donors = read_meta(args.meta)
    root = args.material_root
    candidates = json.loads((root / "noise_official/candidate_statistics.json").read_text())
    selection = json.loads(args.noise_selection.read_text())
    if len({row["candidate_id"] for row in selection}) != 213:
        raise ValueError("本轮必须复用归档的213条选中池")
    families = {
        row.get("uid", row.get("id")): {"tut2018_eval": "TUT", "demand": "DEMAND", "wham": "WHAM"}[row["source_family"]]
        for row in json.loads((root / "noise_official/official_statistics_weighted.json").read_text())
    }
    configuration = json.loads((root / "rir/rir_signal_configuration.json").read_text())
    rir_candidates = {
        row["id"]: row
        for filename in ("but_statistics.json", "synthetic_statistics.json")
        for row in json.loads((root / "rir" / filename).read_text())
    }
    rir_paths = {
        row["target_id"]: rir_candidates[row["candidate_id"]]["local_path"]
        for row in configuration["selection"]["assignments"]
    }
    freeze = json.loads(args.freeze.read_text())
    if not freeze["frozen"]:
        raise ValueError("旋钮尚未冻结")
    plans = make_plan(samples, donors, selection, candidates, rir_paths, families, freeze, args.seed)
    # 禁止混用旧产物；不在错误中留下貌似完整的 data.jsonl。
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in ("noisy", "reference") if args.reference_count else ("noisy",):
        (args.output / folder).mkdir()
    official = load_official(args.official_checkout)
    write_json(args.output / "plan.json", plans)
    write_json(args.output / "freeze.json", freeze)
    selected_ids = {row["candidate_id"] for row in selection}
    write_json(args.output / "noise_assets.json", [row for row in candidates if row["id"] in selected_ids])
    write_json(args.output / "rir_configuration.json", configuration)
    output_rows, diagnostics = [], []
    total_samples = 0
    for index, (sample, plan) in enumerate(zip(samples, plans, strict=True)):
        audio, rate = read_source(sample["audio_path"], args.audio_root)
        speech = audio[:, :1].T
        if rate != plan["fs"]:
            import librosa

            speech = librosa.resample(speech, orig_sr=rate, target_sr=plan["fs"], res_type="soxr_hq")
        noisy, reference, scale = render_dry(official, speech, plan, args.seed, freeze["late_gain"])
        filename = hashlib.sha256(plan["id"].encode()).hexdigest()[:24] + ".wav"
        noisy_path = args.output / "noisy" / filename
        reference_path = args.output / "reference" / filename
        sf.write(noisy_path, noisy.T, plan["fs"], subtype="PCM_16")
        # 只保存显式指定数量的诊断reference；不改变noisy及共同缩放。
        if index < args.reference_count:
            sf.write(reference_path, reference.T, plan["fs"], subtype="PCM_16")
            diagnostics.append(
                {
                    "id": plan["id"],
                    "plan": plan,
                    "scale": scale,
                    **{
                        name: signal_statistics(value, plan["fs"])
                        for name, value in (("dry", speech), ("reference", reference), ("noisy", noisy))
                    },
                }
            )
        output_rows.append(
            {
                **sample,
                "original_audio_path": sample["audio_path"],
                "audio_path": str(noisy_path.resolve()),
                "sampling_rate": plan["fs"],
                "duration": noisy.shape[-1] / plan["fs"],
                "sim_seed": args.seed,
            }
        )
        total_samples += noisy.shape[-1]
        if (index + 1) % 100 == 0:
            print(
                json.dumps({"completed": index + 1, "total": len(samples), "wall_s": time.monotonic() - started}),
                flush=True,
            )
    temporary = args.output / "data.jsonl.partial"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows))
    temporary.rename(args.output / "data.jsonl")
    write_json(args.output / "diagnostics.json", diagnostics)
    write_json(
        args.output / "audit.json",
        {
            "status": "complete",
            "count": len(samples),
            "seed": args.seed,
            "wall_s": time.monotonic() - started,
            "cpu_s": time.process_time() - cpu_started,
            "saved_reference_count": min(len(samples), args.reference_count),
            "samples": total_samples,
            "audio_bytes": sum(path.stat().st_size for path in (args.output / "noisy").iterdir()),
            "effective_types": dict(Counter(row["augmentation"]["kind"] for row in plans)),
            "donor_types": dict(
                Counter(augmentation_parameters(row["donor_augmentation"], row["donor_fs"])["kind"] for row in plans)
            ),
            "rir_count": sum(row["rir_uid"] != "none" for row in plans),
            "inputs_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (args.manifest, args.meta, args.noise_selection, args.freeze)
            },
            "reference_policy": "dry-full-convolution; official early reference for diagnostics only; no inverse",
        },
    )


if __name__ == "__main__":
    main()
