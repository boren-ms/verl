"""本轮数据准备、渲染及归档；所有新产物与 item 147 隔离。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf

ROOT = Path("/tmp/ls_urgent_sim/step1")
MATERIAL = Path("/tmp/urgent24_commercial")
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"
SPLITS = ("test-clean", "test-other", "dev-clean", "dev-other")


def copy(source, destination):
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    if not Path(destination).exists():
        bf.copy(str(source), str(destination))


def prepare_split(split):
    import soundfile as sf

    directory = ROOT / "inputs" / split
    directory.mkdir(exist_ok=True, parents=True)
    manifest = directory / "data.jsonl"
    if manifest.exists():
        return
    if split.startswith("test"):
        upstream = "ls-clean" if split == "test-clean" else "ls-other"
        source = "az://orngwus2cresco/data/boren/data/openasr_jsonl/" + upstream
        copy(source + "/data_zip.jsonl", directory / "upstream.jsonl")
        copy(source + "/audio.zip", directory / "audio.zip")
        samples = [json.loads(line) for line in (directory / "upstream.jsonl").read_text().splitlines()]
        for sample in samples:
            sample["upstream_audio_path"] = sample["audio_path"]
            sample["audio_path"] = str(directory / "audio.zip") + "!" + sample["audio_path"].split("!")[-1]
    else:
        archive = directory / (split + ".tar.gz")
        if not archive.exists():
            copy(PREFIX + "/sources/" + archive.name, archive)
        expected_md5 = {
            "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
            "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
        }
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "md5").hexdigest() != expected_md5[split]:
                raise ValueError(f"OpenSLR MD5不符: {archive}")
        with tarfile.open(archive) as stream:
            stream.extractall(directory, filter="data")
        samples = []
        for transcription in sorted(directory.rglob("*.trans.txt")):
            for line in transcription.read_text().splitlines():
                identifier, text = line.split(" ", 1)
                audio = transcription.parent / (identifier + ".flac")
                info = sf.info(audio)
                samples.append(
                    {
                        "id": identifier,
                        "text": text.lower(),
                        "audio_path": str(audio),
                        "sampling_rate": info.samplerate,
                        "duration": info.duration,
                        "audio_length_s": info.duration,
                        "dataset": "librispeech",
                    }
                )
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("重复LS id")
    manifest.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    print(
        json.dumps(
            {"prepared": split, "count": len(samples), "hours": sum(sample["duration"] for sample in samples) / 3600}
        ),
        flush=True,
    )


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(prepare_split, SPLITS))


def render(split, seed, limit=None):
    name = split + "_seed" + str(seed) + ("_probe" if limit else "")
    output = ROOT / "renders" / name
    if (output / "audit.json").exists():
        print("已有完整渲染: " + name, flush=True)
        return
    arguments = [
        sys.executable,
        "-m",
        "recipe.phimm.tools.ls_urgent_simulate",
        "--manifest",
        str(ROOT / "inputs" / split / "data.jsonl"),
        "--output",
        str(output),
        "--meta",
        "/tmp/urgent24_offset_task/meta.tsv",
        "--material-root",
        str(MATERIAL),
        "--noise-selection",
        str(MATERIAL / "plans/cal_minus/noise_selection.json"),
        "--freeze",
        "reports/urgent24_commercial/r2/freeze.json",
        "--official-checkout",
        str(MATERIAL / "eval/urgent24_official_survey"),
        "--seed",
        str(seed),
    ]
    if limit:
        arguments += ["--limit", str(limit)]
    subprocess.run(arguments, check=True)


def render_all(splits=SPLITS):
    # 两个单线程渲染进程；父进程由 nice/ionice 启动，子进程继承。
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(render, split, seed) for split in splits for seed in (0, 1)]
        for future in futures:
            future.result()


def package():
    output = ROOT / "decode"
    output.mkdir(exist_ok=True)
    manifests = {}
    for split in SPLITS[:2]:
        manifests[split + "_clean"] = ROOT / "inputs" / split / "data.jsonl"
        for seed in (0, 1):
            name = split + "_seed" + str(seed)
            manifests[name] = ROOT / "renders" / name / "data.jsonl"
    archive = ROOT / "decode_audio.tar"
    with tarfile.open(archive, "w") as stream:
        for name, manifest in manifests.items():
            stream.add(manifest, arcname=str(manifest.relative_to(ROOT)))
            if name.endswith("_clean"):
                stream.add(
                    manifest.parent / "audio.zip", arcname=str((manifest.parent / "audio.zip").relative_to(ROOT))
                )
            else:
                stream.add(manifest.parent / "noisy", arcname=str((manifest.parent / "noisy").relative_to(ROOT)))
    receipt = {
        "sha256": hashlib.file_digest(archive.open("rb"), "sha256").hexdigest(),
        "bytes": archive.stat().st_size,
        "manifests": {name: str(path) for name, path in manifests.items()},
    }
    (ROOT / "decode_package.json").write_text(json.dumps(receipt, indent=2))
    bf.copy(str(archive), PREFIX + "/decode_audio.tar", overwrite=True)
    bf.copy(str(ROOT / "decode_package.json"), PREFIX + "/decode_package.json", overwrite=True)
    print(json.dumps(receipt), flush=True)


def archive():
    started = time.monotonic()
    # 上传清单、逐句计划、素材许可、诊断样例及dev音频。test音频也独立持久化。
    for path in sorted(ROOT.rglob("*")):
        if (
            not path.is_file()
            or "inputs" in path.parts
            or "noisy" in path.parts
            or path.suffix in (".tar", ".gz", ".zip")
        ):
            continue
        bf.copy(str(path), PREFIX + "/" + str(path.relative_to(ROOT)), overwrite=True)
    for directory in sorted((ROOT / "renders").iterdir()):
        if directory.name.endswith("_probe"):
            continue
        archive = directory / "audio.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as stream:
            for path in sorted((directory / "noisy").iterdir()):
                stream.write(path, "noisy/" + path.name)
        with zipfile.ZipFile(archive) as stream:
            offsets = {
                info.filename: (info.header_offset + 30 + len(info.filename.encode()) + len(info.extra), info.file_size)
                for info in stream.infolist()
            }
        rows = [json.loads(line) for line in (directory / "data.jsonl").read_text().splitlines()]
        for row in rows:
            offset, length = offsets["noisy/" + Path(row["audio_path"]).name]
            row["audio_path"] = PREFIX + "/renders/" + directory.name + f"/audio.zip!{offset}:{length}"
        target = directory / "data_zip.jsonl"
        target.write_text("".join(json.dumps(row) + "\n" for row in rows))
        for path in (archive, target):
            bf.copy(str(path), PREFIX + "/renders/" + directory.name + "/" + path.name, overwrite=True)
    for source in [
        MATERIAL / "fsd_official/manifest.json",
        MATERIAL / "fsd_official/ATTRIBUTION.md",
        MATERIAL / "plans/cal_minus/noise_selection.json",
    ]:
        bf.copy(str(source), PREFIX + "/materials/" + source.name, overwrite=True)
    for path in sorted((MATERIAL / "licenses").iterdir()):
        if path.is_file():
            bf.copy(str(path), PREFIX + "/materials/licenses/" + path.name, overwrite=True)
    print(json.dumps({"archived_wall_s": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "probe", "render", "package", "archive"])
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    if args.action == "probe":
        render("test-clean", 0, 50)
    elif args.action == "render":
        render_all(args.splits)
    else:
        globals()[{"render": "render_all"}.get(args.action, args.action)]()
