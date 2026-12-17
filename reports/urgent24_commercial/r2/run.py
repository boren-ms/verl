import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf

from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, groups_for, read_meta, write_json, write_meta

ROOT = Path("/tmp/urgent24_commercial/r2")
OLD = ROOT.parent
PREFIX = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/r2"
UPSTREAM = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim"
GRID = [-3.0, -1.5, 0.0, 1.5]
META = Path("/tmp/urgent24_offset_task/meta.tsv")


def now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()


@cache
def family_mapping():
    statistics = json.loads((OLD / "noise_official/official_statistics_weighted.json").read_text())
    names = {"tut2018_eval": "TUT", "demand": "DEMAND", "wham": "WHAM"}
    return {row.get("uid", row.get("id")): names[row["source_family"]] for row in statistics}


def family(row):
    return family_mapping()[row["noise_uid"]]


def group_names(row):
    return groups_for(row) + ["official_noise_family/" + family(row)]


def upload(path, relative=None):
    bf.copy(str(path), PREFIX + "/" + (relative or str(path.relative_to(ROOT))), overwrite=True)


def initialize():
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = read_meta(META)
    strata = defaultdict(list)
    for row in rows:
        key = (
            augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"],
            row["rir_uid"] != "none",
            row["fs"],
            family(row),
        )
        strata[key].append(row["id"])
    folds = [[], [], []]
    for key in sorted(strata):
        counts = [0, 0, 0]
        for identifier in sorted(
            strata[key], key=lambda value: hashlib.sha256(("r2-fold-v1:" + value).encode()).hexdigest()
        ):
            selected = min(range(3), key=lambda index: (counts[index], len(folds[index]), index))
            folds[selected].append(identifier)
            counts[selected] += 1
    result = {
        "created_pst": now(),
        "folds": folds,
        "count": len(rows),
        "family_counts": dict(Counter(family(row) for row in rows)),
        "strata_count": len(strata),
        "meta_sha256": hashlib.sha256(META.read_bytes()).hexdigest(),
    }
    write_json(ROOT / "folds.json", result)
    write_meta(ROOT / "official_meta.tsv", rows)
    upload(ROOT / "folds.json")
    upload(ROOT / "official_meta.tsv")
    print(json.dumps(result, ensure_ascii=False))


def render(name, seed, offsets, late_gain):
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plans" / name
    output = ROOT / "renders" / name
    knobs = {
        "snr_offsets": {},
        "category_weights": {},
        "late_gain": late_gain,
        "family_snr_offsets": offsets,
        "seed": seed,
    }
    knob_path = ROOT / (name + ".knobs.json")
    write_json(knob_path, knobs)
    original = read_meta(META)
    original_by_id = {row["id"]: row for row in original}
    if plan.exists():
        if json.loads((plan / "r2_knobs.json").read_text()) != knobs:
            raise ValueError("已有plan的knobs不同，禁止覆盖")
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "recipe.phimm.tools.urgent24_commercial_plan",
                "--root",
                str(plan),
                "--meta",
                str(META),
                "--noise-root",
                str(OLD / "noise_official"),
                "--rir-root",
                str(OLD / "rir"),
                "--seed",
                str(seed),
                "--knobs",
                str(knob_path),
            ],
            check=True,
        )
        planned = read_meta(plan / "meta.tsv")
        for row in planned:
            row["snr_dB"] = str(float(row["snr_dB"]) + offsets[family(original_by_id[row["id"]])])
        write_meta(plan / "meta.tsv", planned)
        write_json(plan / "r2_knobs.json", knobs)
        write_json(
            plan / "source_provenance.json",
            {
                "noise_selection": json.loads((plan / "noise_selection.json").read_text()),
                "noise_assets": json.loads((OLD / "noise_official/candidate_statistics.json").read_text()),
                "rir_assets": json.loads((OLD / "rir/rir_signal_configuration.json").read_text()),
                "source_policy": "方案A，仅A档许可闭环素材；匹配与上一轮相同，不使用WER逐句选素材。",
            },
        )
    if not output.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "recipe.phimm.tools.urgent24_simulate",
                "render",
                "--meta",
                str(plan / "meta.tsv"),
                "--output",
                str(output),
                "--seed",
                str(seed),
                "--official-param",
                "--speech-kind",
                "reference",
                "--reference-rir-policy",
                "original-transfer",
                "--noise-scp",
                str(plan / "noises.scp"),
                "--rir-scp",
                str(plan / "rirs.scp"),
                "--source-provenance",
                str(plan / "source_provenance.json"),
                "--rir-source-provenance",
                str(OLD / "original_rir_source_provenance.json"),
                "--clean-manifest",
                str(OLD / "eval/clean_data_zip.jsonl"),
                "--clean-root",
                str(OLD / "eval/clean_audio"),
                "--official-checkout",
                str(OLD / "eval/urgent24_official_survey"),
                "--late-gain",
                str(late_gain),
            ],
            check=True,
        )
    audit = json.loads((output / "audit.json").read_text())
    if audit["status"] != "complete" or audit["completed"] != 1000:
        raise ValueError("渲染不完整")
    archive = ROOT / (name + ".tar")
    with tarfile.open(archive, "w") as stream:
        for filename in ["noisy", "data.jsonl", "meta.tsv", "audit.json"]:
            stream.add(output / filename, arcname=str((output / filename).relative_to(ROOT)))
    digest = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
    receipt = ROOT / (name + ".package.json")
    write_json(receipt, {"sha256": digest, "bytes": archive.stat().st_size, "knobs": knobs, "created_pst": now()})
    upload(archive, "renders/" + archive.name)
    upload(receipt, "renders/" + receipt.name)
    for source in sorted(plan.rglob("*")):
        if source.is_file():
            upload(source)
    for filename in ["data.jsonl", "meta.tsv", "audit.json"]:
        upload(output / filename)
    print(json.dumps({"rendered": name, "created_pst": now()}), flush=True)


def decode(name):
    import ray
    from ray.job_submission import JobSubmissionClient

    ROOT.mkdir(exist_ok=True, parents=True)
    receipt = ROOT / (name + ".package.json")
    archive = ROOT / (name + ".tar")
    bf.copy(PREFIX + "/renders/" + receipt.name, str(receipt), overwrite=True)
    package = json.loads(receipt.read_text())
    if not archive.exists():
        bf.copy(PREFIX + "/renders/" + archive.name, str(archive))
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != package["sha256"]:
            raise ValueError("渲染包SHA256不一致")
    with tarfile.open(archive) as stream:
        stream.extractall(ROOT, filter="data")
    manifest = ROOT / "renders" / name / "data.jsonl"
    samples = list(map(json.loads, manifest.read_text().splitlines()))
    if len(samples) != 1000 or not all(Path(row["audio_path"]).exists() for row in samples):
        raise ValueError("音频/条数不符")
    if name.startswith("final"):
        bf.copy(PREFIX + "/freeze.json", str(ROOT / "freeze.json"), overwrite=True)
        frozen = json.loads((ROOT / "freeze.json").read_text())
        if (
            package["knobs"]["family_snr_offsets"] != frozen["offsets"]
            or package["knobs"]["late_gain"] != frozen["late_gain"]
        ):
            raise ValueError("正式解码参数与freeze不符")
    clock = json.loads((ROOT / "gpu_clock.json").read_text())
    used = lambda: 8 * (time.time() - clock["start_unix"]) / 3600
    if used() >= 7.3:
        raise RuntimeError("达到7.3 GPU h软停止点")
    ray.init(address="auto", log_to_driver=False)
    dashboard = ray._private.worker.global_worker.node.address_info["webui_url"]
    client = JobSubmissionClient("http://" + dashboard)
    ray.shutdown()
    identifier = "urgent24-commercial-r2-" + name.replace("_", "-") + "-20261216"
    experiment = "urgent24_commercial_r2_" + name + "_20261216"
    existing = {item.submission_id: item for item in client.list_jobs()}
    if identifier not in existing:
        active = [key for key, info in existing.items() if not info.status.is_terminal()]
        if active:
            raise RuntimeError("pool存在活动作业: " + str(active))
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OAIPKG_DISABLE_META_MISSING": "1",
            "DATA_PATH": "az://orngwus2cresco/data",
            "USER_HOME_PATH": "az://orngwus2cresco/data/boren",
            "USER_DATA_PATH": "az://orngwus2cresco/data/boren/data",
            "USER_OUTPUT_PATH": "az://orngwus2cresco/data/boren/outputs",
        }
        subprocess.run(
            [
                "python",
                "plugins/phimm/submit.py",
                "--submission-id",
                identifier,
                "--evaluate",
                "--config-path",
                "config/v2611_dev/urgent",
                "--config-name",
                "eval_urgent24_commercial",
                "trainer.experiment_name=" + experiment,
                "data.val_data.0.jsonl_paths=" + str(manifest),
            ],
            env=environment,
            check=True,
        )
    while True:
        info = client.get_job_info(identifier)
        if info.status.is_terminal():
            break
        if used() >= 7.3:
            client.stop_job(identifier)
            raise RuntimeError("预算软停止，需立即暂停pool")
        time.sleep(10)
    log = ROOT / (name + ".ray.log")
    log.write_text(client.get_job_logs(identifier))
    upload(log, "logs/" + log.name)
    timing = {
        "job": identifier,
        "status": str(info.status),
        "count": 1000,
        "wall_s": (info.end_time - info.start_time) / 1000,
        "ray_gpu_hours": 8 * (info.end_time - info.start_time) / 3600000,
        "observed_pst": now(),
    }
    write_json(ROOT / (name + ".timing.json"), timing)
    upload(ROOT / (name + ".timing.json"), "logs/" + name + ".timing.json")
    if str(info.status) != "SUCCEEDED":
        raise RuntimeError("解码失败: " + str(info.status))
    target = ROOT / "results" / (name + ".jsonl")
    target.parent.mkdir(exist_ok=True)
    bf.copy("/root/checkpoints/v2611_eval/" + experiment + "/val_data_gen/0.jsonl", str(target), overwrite=True)
    upload(target)
    print(json.dumps(timing), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "render", "decode"])
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--late-gain", type=float, default=1.0)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.action == "init":
        initialize()
    elif args.action == "decode":
        decode(args.name)
    else:
        if args.freeze:
            frozen = json.loads((ROOT / "freeze.json").read_text())
            render(args.name, args.seed, frozen["offsets"], frozen["late_gain"])
        else:
            render(args.name, args.seed, dict.fromkeys(["TUT", "DEMAND", "WHAM"], args.offset), args.late_gain)


if __name__ == "__main__":
    main()
