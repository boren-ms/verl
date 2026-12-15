import argparse
import datetime
import hashlib
import json
import os
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf
from ray.job_submission import JobSubmissionClient

from scripts.e22_hard_segs.analyze import rows

MODEL = "az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4a/global_step_2289/qwen_hf/"
ROOT = "az://orngwus2cresco/data/boren/data/Training/e22_hard_segs_20261215_v1/selection/"
PUBLISH = "az://orngwus2cresco/data/boren/outputs/e22_hard_segs/stage2_bridge_20261215/"
WORK = Path("/root/e22-pilot-bridge")


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def publish(path):
    bf.copy(str(path), PUBLISH + path.name, overwrite=True)


def prepare():
    WORK.mkdir(exist_ok=True)
    sample = []
    manifest_hashes = {}
    for source, suffix in (("apptek", "apptek_quartr/apptek_selected.jsonl"),
                           ("voxpopuli", "voxpopuli/voxpopuli_selected.jsonl"),
                           ("quartr", "apptek_quartr/quartr_selected.jsonl")):
        with bf.BlobFile(ROOT + suffix, "rb") as stream:
            raw = stream.read()
        manifest_hashes[source] = hashlib.sha256(raw).hexdigest()
        population = sorted((json.loads(line) for line in raw.splitlines()), key=lambda row: row["id"])
        chosen = random.Random("20261215:" + source).sample(population, 50)
        sample.extend(chosen)
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sorted(sample, key=lambda row: row["id"]))
    path = WORK / "sample.jsonl"
    if path.exists() and path.read_text() != raw:
        raise ValueError("拒绝覆盖已冻结的小样本")
    path.write_text(raw)
    publish(path)
    audit = {"seed": "20261215:{source}", "counts": dict(Counter(row["source"] for row in sample)),
             "hours": sum(row["audio_length"] for row in sample) / 3600,
             "sample_sha256": hashlib.sha256(raw.encode()).hexdigest(), "selection_sha256": manifest_hashes}
    (WORK / "sample-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    publish(WORK / "sample-audit.json")
    destination = WORK / "model"
    destination.mkdir(exist_ok=True)

    def download(name):
        target = destination / name
        if not target.exists() or target.stat().st_size != bf.stat(MODEL + name).size:
            bf.copy(MODEL + name, str(target), overwrite=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(download, bf.listdir(MODEL)))
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with (destination / "model.safetensors").open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    assert md5.hexdigest() == "8c57558a803ad8b044643446b995e3ba"
    assert sha256.hexdigest() == "a8748be77a8b9d804d49d77fdf27793198d3834289120bc3075d4cfc410d0dd4"
    proof = {"verified_utc": now().isoformat(), "model_uri": MODEL, "md5": md5.hexdigest(),
             "sha256": sha256.hexdigest(), "bytes": (destination / "model.safetensors").stat().st_size,
             "method_zh": "远程逐字节读取权重，流式复算MD5与SHA256，非只读取Blob属性"}
    (WORK / "model-proof.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    publish(WORK / "model-proof.json")
    print(json.dumps({"sample": audit, "model": proof}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--hard-only", action="store_true")
    parser.add_argument("--segments-only", action="store_true")
    args = parser.parse_args()
    deadline = datetime.datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
    if args.skip_prepare:
        assert (WORK / "model-proof.json").exists() and (WORK / "sample-audit.json").exists()
    else:
        prepare()
    client = JobSubmissionClient("http://localhost:8265")
    existing = {job.submission_id for job in client.list_jobs()}
    env = {**os.environ, "DATA_PATH": "az://orngwus2cresco/data",
           "USER_HOME_PATH": "az://orngwus2cresco/data/boren",
           "USER_DATA_PATH": "az://orngwus2cresco/data/boren/data",
           "USER_OUTPUT_PATH": "az://orngwus2cresco/data/boren/outputs"}
    status_path = WORK / "status.json"
    status = json.loads(status_path.read_text())["jobs"] if status_path.exists() else {}
    if args.segments_only:
        stages = (("bridge_segments", "e22-bridge-segments-20261215"),)
    elif args.hard_only:
        stages = (("bridge_hard", "e22-bridge-hard-20261215-r1"),)
    else:
        stages = (("bridge", "e22-bridge-step0-20261215"), ("bridge_hard", "e22-bridge-hard-20261215-r1"))
    for config, submission in stages:
        if now() >= deadline:
            raise SystemExit("预算保护：不再提交后续推理")
        if submission not in existing:
            subprocess.run(["python", "plugins/phimm/submit.py", "--submission-id", submission, "--evaluate",
                            "--config-path", "/root/code/verl/scripts/e22_hard_segs", "--config-name", config],
                           env=env, check=True)
        while True:
            state = str(client.get_job_status(submission)).lower().rsplit(".", 1)[-1]
            status[submission] = state
            log = client.get_job_logs(submission)
            (WORK / (submission + ".log")).write_text(log)
            (WORK / "status.json").write_text(json.dumps({"utc": now().isoformat(), "jobs": status}, indent=2))
            print(now().isoformat(), submission, state, "日志字节", len(log.encode()), flush=True)
            print("\n".join(line[:300] for line in log.splitlines()[-2:]), flush=True)
            if now() >= deadline:
                if state in ("pending", "running"):
                    client.stop_job(submission)
                raise SystemExit("预算保护已停止本任务推理，请核验并暂停自建pool")
            if state == "succeeded":
                publish(WORK / "status.json")
                break
            if state in ("failed", "stopped"):
                raise SystemExit("推理异常结束，请核验资源")
            time.sleep(30)
    print("本次指定推理阶段已完成；没有训练", now().isoformat(), flush=True)


if __name__ == "__main__":
    main()
