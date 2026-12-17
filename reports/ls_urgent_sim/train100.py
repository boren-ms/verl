"""按全量LS三个split比例固定抽12800条，单进程模拟并回读归档。"""

import argparse
import ast
import hashlib
import io
import json
import struct
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf
import soundfile as sf
from blobfile import _azure, _ops

POPULATION = {"train-clean-100": 28539, "train-clean-360": 104014, "train-other-500": 148688}
SAMPLE_SEED = 20261217
SIM_SEED = 0
COUNT = 12800
ROOT = Path("/tmp/ls_urgent_sim/train_100step")
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/train_100step"
SOURCE = "az://orngwus2cresco/data/boren/data/LibriSpeech/asr_train_transcribe.tsv"
MATERIAL = Path("/tmp/urgent24_commercial")


def quotas(count, population):
    total = sum(population.values())
    result = {k: count * n // total for k, n in population.items()}
    order = sorted(population, key=lambda k: (-(count * population[k] % total), k))
    for key in order[: count - sum(result.values())]:
        result[key] += 1
    return result


def select_rows(rows, count, seed, population):
    groups = defaultdict(list)
    for row in rows:
        groups[row["ls_split"]].append(row)
    if {key: len(value) for key, value in groups.items()} != population:
        raise ValueError("不是要求的完整LS三分区母体")
    if len({row["id"] for row in rows}) != sum(population.values()):
        raise ValueError("母体ID重复")
    selected = []
    for split, n in quotas(count, population).items():

        def rank(row, split=split):
            return hashlib.sha256(f"{seed}\0{split}\0{row['id']}".encode()).digest(), row["id"]

        selected.extend(sorted(groups[split], key=rank)[:n])
    return selected


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "selected.jsonl").exists():
        return
    if bf.exists(PREFIX + "/selection.json"):
        for name in ("selection.json", "selected.jsonl"):
            bf.copy(PREFIX + "/" + name, str(ROOT / name), overwrite=True)
        receipt = json.loads((ROOT / "selection.json").read_text())
        if receipt["count"] != COUNT or receipt["sample_seed"] != SAMPLE_SEED:
            raise ValueError("归档抽样数量或seed不同")
        if hashlib.sha256((ROOT / "selected.jsonl").read_bytes()).hexdigest() != receipt["selected_sha256"]:
            raise ValueError("归档清单SHA256不同")
        print("已读取完整母体归档抽样", receipt["selected"], flush=True)
        return
    source = ROOT / "source.tsv"
    if not source.exists():
        bf.copy(SOURCE, str(source))
    rows = []
    for line in source.read_text().splitlines():
        identifier, paths, messages = line.split("\t", 2)
        paths = ast.literal_eval(paths)
        messages = ast.literal_eval(messages)
        if len(paths) != 1 or len(messages) != 1:
            raise ValueError("不是独立LS句子")
        path = paths[0].split("/LibriSpeech/", 1)[1]
        split = path.split("/")[0]
        if split not in POPULATION:
            raise ValueError("TSV包含非训练split")
        transcripts = [m["content"] for m in messages[0]["messages"] if m["role"] == "assistant"]
        if len(transcripts) != 1:
            raise ValueError("缺少唯一原始transcript")
        rows.append(
            {
                "id": identifier.removesuffix(".flac"),
                "text": transcripts[0],
                "audio_path": "az://orngwus2cresco/data/boren/data/LibriSpeech/" + path,
                "sampling_rate": 16000,
                "ls_split": split,
            }
        )
    tsv_population = dict(Counter(row["ls_split"] for row in rows))
    known = {row["id"]: row for row in rows}
    inventory = ROOT / "population.jsonl"
    if not inventory.exists():
        with inventory.open("w") as stream:
            for split in POPULATION:
                prefix = "az://orngwus2cresco/data/boren/data/LibriSpeech/" + split + "/"
                n = 0
                # 平铺Azure前缀分页，避免递归glob逐目录请求造成大量小请求。
                for entry in _azure.list_blobs(_ops.default_context._conf, prefix):
                    if not entry.path.endswith(".flac"):
                        continue
                    identifier = Path(entry.path).stem
                    row = known.get(identifier) or {
                        "id": identifier,
                        "audio_path": entry.path,
                        "sampling_rate": 16000,
                        "ls_split": split,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
                print("完整FLAC目录", split, n, flush=True)
    rows = [json.loads(line) for line in inventory.read_text().splitlines()]
    selected = select_rows(rows, COUNT, SAMPLE_SEED, POPULATION)
    supplemented = []
    for row in selected:
        if "text" not in row:
            identifier = row["id"]
            transcript = row["audio_path"].rsplit("/", 1)[0] + "/" + "-".join(identifier.split("-")[:2]) + ".trans.txt"
            with bf.BlobFile(transcript, "r") as stream:
                texts = dict(line.rstrip().split(" ", 1) for line in stream if line.strip())
            row["text"] = texts[identifier]
            supplemented.append(identifier)
    (ROOT / "selected.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    receipt = {
        "source": SOURCE,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "population": POPULATION,
        "tsv_population": tsv_population,
        "population_inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "supplemented_selected_transcripts": supplemented,
        "population_total": sum(POPULATION.values()),
        "selected": quotas(COUNT, POPULATION),
        "sample_seed": SAMPLE_SEED,
        "simulation_seed": SIM_SEED,
        "count": COUNT,
        "selection": "分层内按SHA256(seed\\0split\\0id)排序取前n，配额按最大余数法分配",
        "selected_sha256": hashlib.sha256((ROOT / "selected.jsonl").read_bytes()).hexdigest(),
    }
    (ROOT / "selection.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    for name in ("selected.jsonl", "selection.json", "population.jsonl"):
        bf.copy(str(ROOT / name), PREFIX + "/" + name, overwrite=True)


def render():
    if (ROOT / "render/audit.json").exists():
        return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.phimm.tools.ls_urgent_simulate",
            "--manifest",
            str(ROOT / "selected.jsonl"),
            "--output",
            str(ROOT / "render"),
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
            str(SIM_SEED),
            "--reference-count",
            "0",
        ],
        check=True,
    )


def zip_offsets(path):
    """读取local header长度；中央目录的Zip64 offset extra并非local extra。"""
    offsets = {}
    with zipfile.ZipFile(path) as archive, Path(path).open("rb") as stream:
        for info in archive.infolist():
            stream.seek(info.header_offset)
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("ZIP local header损坏")
            name_length, extra_length = struct.unpack("<HH", header[26:30])
            offsets[info.filename] = (info.header_offset + 30 + name_length + extra_length, info.file_size)
    return offsets


def archive():
    output = ROOT / "render"
    rows = [json.loads(line) for line in (output / "data.jsonl").read_text().splitlines()]
    if len(rows) != COUNT or len({row["id"] for row in rows}) != COUNT:
        raise ValueError("条数不符")
    if (output / "reference").exists():
        raise ValueError("本轮不得生成reference")
    noise = {row["id"]: row for row in json.loads((output / "noise_assets.json").read_text())}
    rir = json.loads((output / "rir_configuration.json").read_text())
    assignments = {row["target_id"]: row["candidate_id"] for row in rir["selection"]["assignments"]}
    plans = json.loads((output / "plan.json").read_text())
    if {row["id"] for row in plans} != {row["id"] for row in rows}:
        raise ValueError("逐条许可plan覆盖不全")
    licenses = ROOT / "licenses.jsonl"
    with licenses.open("w") as stream:
        for plan in plans:
            noise_asset = noise[plan["candidate_id"]]
            rir_asset = None
            if plan["rir_uid"] != "none":
                candidate = assignments[plan["rir_uid"]]
                rir_asset = {"candidate_id": candidate, **rir["assets"][candidate]}
            stream.write(
                json.dumps(
                    {
                        "id": plan["id"],
                        "speech": {
                            "dataset": "LibriSpeech",
                            "license": "CC-BY-4.0",
                            "source": "https://www.openslr.org/12/",
                        },
                        "noise": noise_asset,
                        "rir_uid": plan["rir_uid"],
                        "rir": rir_asset,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    digests = []
    frames = 0
    archive = ROOT / "audio.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as stream:
        for row in rows:
            path = Path(row["audio_path"])
            info = sf.info(path)
            if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
                raise ValueError("输出不是16k mono PCM16")
            frames += info.frames
            digests.append(
                {
                    "id": row["id"],
                    "file": "noisy/" + path.name,
                    "frames": info.frames,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            stream.write(path, "noisy/" + path.name)
    offsets = zip_offsets(archive)
    for row in rows:
        offset, length = offsets["noisy/" + Path(row["audio_path"]).name]
        row["audio_path"] = PREFIX + f"/audio.zip!{offset}:{length}"
    manifest = ROOT / "data.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (ROOT / "audio_sha256.json").write_text(json.dumps(digests, indent=2))
    with archive.open("rb") as stream:
        archive_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    bf.copy(str(archive), PREFIX + "/audio.zip", overwrite=True)
    for path in [
        manifest,
        ROOT / "selected.jsonl",
        ROOT / "selection.json",
        ROOT / "audio_sha256.json",
        licenses,
        *output.glob("*.json"),
    ]:
        bf.copy(str(path), PREFIX + "/" + path.name, overwrite=True)
    for source in [
        MATERIAL / "fsd_official/manifest.json",
        MATERIAL / "fsd_official/ATTRIBUTION.md",
        MATERIAL / "plans/cal_minus/noise_selection.json",
    ]:
        bf.copy(str(source), PREFIX + "/materials/" + source.name, overwrite=True)
    for source in (MATERIAL / "licenses").iterdir():
        if source.is_file():
            bf.copy(str(source), PREFIX + "/materials/licenses/" + source.name, overwrite=True)
    with bf.BlobFile(PREFIX + "/data.jsonl", "rb", streaming=True) as stream:
        manifest_back = stream.read()
    if manifest_back != manifest.read_bytes() or len(manifest_back.splitlines()) != COUNT:
        raise ValueError("manifest回读计数或SHA256不一致")
    with bf.BlobFile(PREFIX + "/licenses.jsonl", "rb", streaming=True) as stream:
        licenses_back = stream.read()
    if licenses_back != licenses.read_bytes() or len(licenses_back.splitlines()) != COUNT:
        raise ValueError("逐条许可回读计数或SHA256不同")
    with bf.BlobFile(PREFIX + "/audio.zip", "rb", streaming=True) as stream:
        readback = hashlib.file_digest(stream, "sha256").hexdigest()
    if readback != archive_digest:
        raise ValueError("音频整卷回读SHA256不同")
    audit = json.loads((output / "audit.json").read_text())
    selection = json.loads((ROOT / "selection.json").read_text())
    if frames != audit["samples"]:
        raise ValueError("帧数不符")
    stats = {
        "count": COUNT,
        "sample_seed": SAMPLE_SEED,
        "population_source_revision": selection.get("source_revision"),
        "existing_raw_count": selection.get("existing_raw_count"),
        "supplemented_original_count": len(selection.get("supplemented_selected_originals", [])),
        "selection_sha256": hashlib.sha256((ROOT / "selection.json").read_bytes()).hexdigest(),
        "simulation_seed": SIM_SEED,
        "population": POPULATION,
        "selected": quotas(COUNT, POPULATION),
        "audio_hours": frames / 16000 / 3600,
        "render_cpu_s": audit["cpu_s"],
        "cpu_s_per_utterance": audit["cpu_s"] / COUNT,
        "render_wall_s": audit["wall_s"],
        "wall_s_per_utterance": audit["wall_s"] / COUNT,
        "audio_zip_bytes": archive.stat().st_size,
        "audio_zip_sha256": archive_digest,
        "manifest_sha256": hashlib.sha256(manifest_back).hexdigest(),
        "readback_count": COUNT,
        "readback_license_count": COUNT,
        "licenses_sha256": hashlib.sha256(licenses_back).hexdigest(),
        "readback_audio_zip_sha256": readback,
        "saved_reference_count": 0,
        "training_submitted": False,
        "render_concurrency": 1,
    }
    (ROOT / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    bf.copy(str(ROOT / "summary.json"), PREFIX + "/summary.json", overwrite=True)
    print("TRAIN100_COMPLETE=" + json.dumps(stats, ensure_ascii=False), flush=True)


def repair_index():
    """复用已校验音频卷，逐项核对实际ZIP payload并发布修正后的range索引。"""
    archive = ROOT / "audio.zip"
    stats = json.loads((ROOT / "summary.json").read_text())
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != stats["audio_zip_sha256"]:
            raise ValueError("待核验音频卷SHA256变化")
    rows = [json.loads(line) for line in (ROOT / "render/data.jsonl").read_text().splitlines()]
    digests = {row["id"]: row for row in json.loads((ROOT / "audio_sha256.json").read_text())}
    if len(rows) != COUNT or {row["id"] for row in rows} != set(digests):
        raise ValueError("ZIP索引核验覆盖不全")
    offsets = zip_offsets(archive)
    large_offsets = 0
    with archive.open("rb") as stream:
        for row in rows:
            offset, length = offsets["noisy/" + Path(row["audio_path"]).name]
            stream.seek(offset)
            payload = stream.read(length)
            if hashlib.sha256(payload).hexdigest() != digests[row["id"]]["sha256"]:
                raise ValueError("range payload与逐音频SHA256不一致")
            info = sf.info(io.BytesIO(payload))
            if info.frames != digests[row["id"]]["frames"] or info.samplerate != 16000 or info.channels != 1:
                raise ValueError("range payload帧数或格式不符")
            row["audio_path"] = PREFIX + f"/audio.zip!{offset}:{length}"
            large_offsets += offset >= 2**32
    manifest = ROOT / "data.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    bf.copy(str(manifest), PREFIX + "/data.jsonl", overwrite=True)
    with bf.BlobFile(PREFIX + "/data.jsonl", "rb", streaming=True) as stream:
        back = stream.read()
    if back != manifest.read_bytes() or len(back.splitlines()) != COUNT:
        raise ValueError("ZIP索引修正后回读不符")
    stats.update(
        manifest_sha256=hashlib.sha256(back).hexdigest(),
        zip_index_verified_count=COUNT,
        zip64_large_offset_count=large_offsets,
    )
    (ROOT / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    bf.copy(str(ROOT / "summary.json"), PREFIX + "/summary.json", overwrite=True)
    print("TRAIN100_INDEX_VERIFIED=" + json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "render", "archive", "repair_index", "all"])
    args = parser.parse_args()
    started = time.monotonic()
    for name in ["prepare", "render", "archive", "repair_index"] if args.action == "all" else [args.action]:
        globals()[name]()
    print("总墙钟秒", time.monotonic() - started, flush=True)
