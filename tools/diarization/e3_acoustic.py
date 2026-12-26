"""E3固定声学配置：本地Silero VAD、CAM++、谱聚类；不读取参考标注。"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SETTINGS = {
    "vad_threshold": 0.5,
    "min_speech_ms": 250,
    "min_silence_ms": 100,
    "speech_pad_ms": 30,
    "embedding_window_s": 1.5,
    "embedding_hop_s": 0.75,
    "affinity_top_fraction": 0.1,
    "max_speakers": 10,
    "random_state": 0,
    "overlap_detection": False,
}


def vad(args):
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    torch.set_num_threads(1)
    model = load_silero_vad()
    result = []
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        audio = args.audio / Path(row["audio_path"]).name
        waveform, rate = sf.read(audio, dtype="float32")
        if rate != 16000 or waveform.ndim != 1:
            raise ValueError(f"Expected mono16kHz: {audio}")
        regions = get_speech_timestamps(
            torch.from_numpy(waveform),
            model,
            sampling_rate=rate,
            threshold=SETTINGS["vad_threshold"],
            min_speech_duration_ms=SETTINGS["min_speech_ms"],
            min_silence_duration_ms=SETTINGS["min_silence_ms"],
            speech_pad_ms=SETTINGS["speech_pad_ms"],
        )
        windows = []
        for region in regions:
            start, end = region["start"] / rate, region["end"] / rate
            centers = np.arange(start + min(0.75, (end - start) / 2), end, 0.75).tolist()
            if not centers:
                centers = [(start + end) / 2]
            cuts = [start, *[(a + b) / 2 for a, b in zip(centers, centers[1:], strict=False)], end]
            for index, center in enumerate(centers):
                windows.append(
                    {
                        "start": max(start, center - 0.75),
                        "end": min(end, center + 0.75),
                        "turn_start": cuts[index],
                        "turn_end": cuts[index + 1],
                    }
                )
        result.append({"id": row["id"], "audio_name": audio.name, "windows": windows})
        print("VAD_COMPLETE", row["id"], len(windows), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "vad.json").write_text(json.dumps({"settings": SETTINGS, "sessions": result}, indent=2) + "\n")


def embed(args):
    from e123_decode import used_budget

    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Acoustic GPU phase requires the owned pool")
    if used_budget() >= 46:
        raise RuntimeError("Budget reserve reached before CUDA initialization")
    import soundfile as sf
    from vibevoice_asr.moss.speaker_link import CamPP

    model = CamPP(args.campplus, "cuda")
    metadata = json.loads((args.output / "vad.json").read_text())
    for row in metadata["sessions"]:
        path = args.output / f"{row['id']}.npz"
        if path.exists():
            continue
        waveform, rate = sf.read(args.audio / row["audio_name"], dtype="float32")
        vectors = []
        for window in row["windows"]:
            if used_budget() >= 46:
                raise RuntimeError("Budget reserve reached before another acoustic embedding")
            sample = waveform[round(window["start"] * rate) : round(window["end"] * rate)]
            sample = np.pad(sample, (0, max(0, 6400 - len(sample))))
            vectors.append(model.embed(sample))
        np.savez_compressed(path, embeddings=np.asarray(vectors))
        print("EMBED_COMPLETE", row["id"], len(vectors), flush=True)


def cluster(args):
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans

    metadata = json.loads((args.output / "vad.json").read_text())
    turns, audit = [], {}
    for row in metadata["sessions"]:
        vectors = np.load(args.output / f"{row['id']}.npz")["embeddings"]
        count = len(vectors)
        if count < 2:
            labels, eigenvalues, speakers = np.zeros(count, dtype=int), [], min(1, count)
        else:
            vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            similarity = np.clip(vectors @ vectors.T, 0, 1)
            np.fill_diagonal(similarity, 0)
            neighbors = max(1, int(np.ceil(count * SETTINGS["affinity_top_fraction"])))
            indices = np.argpartition(similarity, -neighbors, axis=1)[:, -neighbors:]
            affinity = np.zeros_like(similarity)
            affinity[np.arange(count)[:, None], indices] = similarity[np.arange(count)[:, None], indices]
            affinity = (affinity + affinity.T) / 2
            scale = np.sqrt(np.maximum(affinity.sum(axis=1), 1e-12))
            laplacian = np.eye(count) - affinity / scale[:, None] / scale[None, :]
            last = min(SETTINGS["max_speakers"], count - 1)
            values, basis = eigh(laplacian, subset_by_index=(0, last), check_finite=False)
            speakers = int(np.argmax(np.diff(values)) + 1)
            basis = basis[:, :speakers]
            basis /= np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1e-12)
            labels = KMeans(n_clusters=speakers, random_state=0, n_init=10).fit_predict(basis)
            eigenvalues = values.tolist()
        current = []
        for window, speaker in zip(row["windows"], labels, strict=True):
            start, end = window["turn_start"], window["turn_end"]
            if current and current[-1][2] == speaker and abs(current[-1][1] - start) < 1e-7:
                current[-1][1] = end
            else:
                current.append([start, end, int(speaker)])
        turns.extend(
            f"SPEAKER {row['id']} 1 {start:.6f} {end - start:.6f} <NA> <NA> A{speaker:02d} <NA> <NA>\n"
            for start, end, speaker in current
        )
        audit[row["id"]] = {"embeddings": count, "speakers": speakers, "eigenvalues": eigenvalues}
        print("CLUSTER_COMPLETE", row["id"], speakers, flush=True)
    (args.output / "acoustic.rttm").write_text("".join(turns))
    (args.output / "cluster.json").write_text(json.dumps({"settings": SETTINGS, "sessions": audit}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("vad", "embed", "cluster"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campplus", default="/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt")
    parser.add_argument("--embedding-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase != "embed" and (os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("CPU phases require nice19 and hidden GPU")
    if args.phase == "embed" and not args.embedding_worker:
        from e1_run_train import verify_guard
        from e123_decode import run

        verify_guard()
        run([sys.executable, *sys.argv, "--embedding-worker"], dict(os.environ))
    else:
        {"vad": vad, "embed": embed, "cluster": cluster}[args.phase](args)
