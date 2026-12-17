"""Measure same-file noise crop proxies on a remote, CPU-only worker."""

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import shutil
import time
import zipfile
from pathlib import Path

import blobfile as bf
import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT = None
MODEL = None
SOURCE_PATHS = None


def load_analysis():
    path = Path(__file__).with_name("urgent24_offset_analysis.py")
    spec = importlib.util.spec_from_file_location("offset_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_audio(rows):
    sources = {item["official_uid"]: item for item in json.loads((ROOT / "provenance.json").read_text())["sources"]}
    requested = {row["noise_uid"] for row in rows}
    destination = ROOT / "noise"
    destination.mkdir(exist_ok=True)
    found = {}

    def tut_archive(number):
        path = f"az://orngwus2cresco/data/boren/data/noise/tut2018_eval/TUT-urban-acoustic-scenes-2018-evaluation.audio.{number}.zip"
        extracted = {}
        with bf.BlobFile(path, "rb") as raw, zipfile.ZipFile(raw) as archive:
            for member in archive.infolist():
                uid = "tut_urban_acoustic_scenes_2018_eval_" + Path(member.filename).stem
                if uid not in requested or not member.filename.endswith(".wav"):
                    continue
                target = destination / (uid + ".wav")
                if not target.exists():
                    with archive.open(member) as reader, target.open("wb") as writer:
                        shutil.copyfileobj(reader, writer, length=1024 * 1024)
                if hashlib.sha256(target.read_bytes()).hexdigest() != sources[uid]["sha256"]:
                    raise ValueError("TUT hash mismatch: " + uid)
                extracted[uid] = str(target)
        print(json.dumps({"tut_archive": number, "extracted": len(extracted)}), flush=True)
        return extracted

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for extracted in executor.map(tut_archive, range(1, 7)):
            found.update(extracted)
    members = []
    for family in ("demand", "wham"):
        with bf.BlobFile(
            f"az://orngwus2cresco/data/boren/data/noise/urgent24_original_noise/{family}/members.integrity.json", "r"
        ) as stream:
            members.extend(item for item in json.load(stream)["members"] if item["official_uid"] in requested)

    def original_member(item):
        target = destination / (item["official_uid"] + ".wav")
        if not target.exists():
            bf.copy(item["blob"], str(target))
        if hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Original source hash mismatch")
        return item["official_uid"], str(target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        found.update(executor.map(original_member, members))
    if set(found) != requested:
        raise ValueError("Missing source paths: " + str(requested - found.keys()))
    (ROOT / "analysis_sources.json").write_text(json.dumps(found, indent=2))
    print(json.dumps({"original_audio_ready": len(found)}), flush=True)


def initialize(root):
    global MODEL, SOURCE_PATHS, ROOT
    ROOT = Path(root)
    import torch
    from silero_vad import load_silero_vad

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL = load_silero_vad(onnx=True)
    SOURCE_PATHS = json.loads((ROOT / "analysis_sources.json").read_text())


def metrics(audio):
    import torch
    from silero_vad import get_speech_timestamps

    segments = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(audio)),
        MODEL,
        sampling_rate=16000,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
    )
    frequencies, _, spectra = signal.stft(audio, fs=16000, nperseg=512, noverlap=256, boundary=None, padded=False)
    power = np.abs(spectra).astype("float64") ** 2
    average = power.mean(axis=1)
    energy = power.sum(axis=0)
    normalized = power / (power.sum(axis=0, keepdims=True) + 1e-20)
    rolloff = float(frequencies[min(np.searchsorted(np.cumsum(average), 0.95 * average.sum()), len(frequencies) - 1)])
    return {
        "raw_rms": float(np.sqrt(np.mean(audio.astype("float64") ** 2))),
        "frame_energy_cv": float(energy.std() / (energy.mean() + 1e-20)),
        "silero_speech_fraction": sum(item["end"] - item["start"] for item in segments) / len(audio),
        "rolloff95_hz": rolloff,
        "normalized_spectral_l1_change": float(np.abs(np.diff(normalized, axis=1)).sum(axis=0).mean()),
    }


def measure(row):
    source, rate = sf.read(SOURCE_PATHS[row["noise_uid"]], dtype="float32", always_2d=True)
    divisor = math.gcd(rate, 16000)
    source = signal.resample_poly(source[:, 0], 16000 // divisor, rate // divisor)
    required = round(row["speech_frames"] * 16000 / row["fs"])

    def fragment(offset):
        position = round(offset * 16000 / row["fs"])
        if len(source) > required:
            position = min(position, len(source) - required)
            return source[position : position + required]
        if len(source) < required:
            position = min(position, required - len(source))
            return np.pad(source, (position, required - len(source) - position), mode="wrap")
        return source

    generator = np.random.default_rng(20261216 + int(row["id"].split("_")[-1]))
    margin = abs(row["noise_frames"] - row["speech_frames"])
    offsets = [int(generator.integers(margin)) if margin else 0 for _ in range(8)]
    official = metrics(fragment(row["offset"]))
    random_values = [metrics(fragment(offset)) for offset in offsets]
    return {
        **row,
        "official": official,
        "random_offsets": offsets,
        "random_mean": {key: float(np.mean([item[key] for item in random_values])) for key in official},
        "random_all": random_values,
    }


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive-prefix")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    ROOT = args.root
    started = time.time()
    analysis = load_analysis()
    rows = json.loads((ROOT / "verified_offsets.json").read_text())
    if not (ROOT / "analysis_sources.json").exists():
        prepare_audio(rows)
    output = ROOT / "paired_signal_metrics.jsonl"
    completed = {json.loads(line)["id"] for line in output.read_text().splitlines()} if output.exists() else set()
    with (
        output.open("a") as stream,
        concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(str(ROOT),)
        ) as executor,
    ):
        for count, item in enumerate(
            executor.map(measure, [row for row in rows if row["id"] not in completed], chunksize=2), 1
        ):
            stream.write(json.dumps(item) + "\n")
            stream.flush()
            if count % 50 == 0:
                print(json.dumps({"measured": count, "wall_s": time.time() - started}), flush=True)
    results = [json.loads(line) for line in output.read_text().splitlines()]
    summary = analysis.paired_signal_statistics(results)
    summary["wall_s"] = time.time() - started
    summary["method"] = {
        "random_crops_per_utterance": 8,
        "seed": 20261216,
        "workers": args.workers,
        "audio": "channel0, scipy polyphase16k, offset time rounded to nearest16k sample",
        "speech_vad": "Silero packaged ONNX threshold0.5 min_speech250ms min_silence100ms pad30ms",
        "inference": "Raw RMS is canceled by target SNR scaling; low rolloff or CV is not itself proof of easier ASR",
    }
    (ROOT / "paired_signal_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    analysis.plot_signal_comparison(results, ROOT / "paired_signal_none.png")
    if args.archive_prefix:
        for name in (
            "paired_signal_metrics.jsonl",
            "paired_signal_summary.json",
            "analysis_sources.json",
            "offset_statistics.json",
            "verified_offsets.json",
            "offset_histograms.png",
            "offset_relationships.png",
            "paired_signal_none.png",
        ):
            bf.copy(str(ROOT / name), f"{args.archive_prefix.rstrip('/')}/{name}", overwrite=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
