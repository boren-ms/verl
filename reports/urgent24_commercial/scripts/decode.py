import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import blobfile as bf
import ray
from ray.job_submission import JobSubmissionClient

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--dev", action="store_true")
parser.add_argument("--freeze-name", default="freeze.json")
parser.add_argument("--attempt", type=int, default=1)
args = parser.parse_args()
if args.attempt < 1:
    raise ValueError("attempt必须为正整数")
root = Path("/tmp/urgent24_commercial")
root.mkdir(exist_ok=True, parents=True)
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial"
receipt = root / (args.name + ".package.json")
archive = root / (args.name + ".tar")
bf.copy(prefix + "/renders/" + receipt.name, str(receipt), overwrite=True)
package = json.loads(receipt.read_text())
if not archive.exists():
    bf.copy(prefix + "/renders/" + archive.name, str(archive))
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != package["sha256"]:
        raise ValueError("渲染包 SHA256 不一致。")
with tarfile.open(archive) as stream:
    stream.extractall(root, filter="data")
output = root / "renders" / args.name
manifest = output / ("dev.jsonl" if args.dev else "data.jsonl")
rows = list(map(json.loads, manifest.read_text().splitlines()))
if len(rows) != (500 if args.dev else 1000) or not all(Path(row["audio_path"]).exists() for row in rows):
    raise ValueError("评测条数或音频路径有误。")
if not args.dev:
    bf.copy(prefix + "/" + args.freeze_name, str(root / args.freeze_name), overwrite=True)
    if not json.loads((root / args.freeze_name).read_text())["frozen"]:
        raise ValueError("test 解码前必须冻结。")
tag = args.name + ("_dev" if args.dev else "_full")
identifier = "urgent24-commercial-" + tag.replace("_", "-") + "-20261216"
experiment = "urgent24_commercial_" + tag + "_20261216"
attempt_tag = tag
if args.attempt > 1:
    identifier += "-r" + str(args.attempt)
    experiment += "_r" + str(args.attempt)
    attempt_tag += ".attempt" + str(args.attempt)
ray.init(address="auto", log_to_driver=False)
dashboard = ray._private.worker.global_worker.node.address_info["webui_url"]
client = JobSubmissionClient("http://" + dashboard)
ray.shutdown()
clock = json.loads((root / "gpu_clock.json").read_text())
soft_limit = clock["budget_gpu_hours"] - 2
if clock["gpu_count"] != 8 or 8 * (time.time() - clock["start_unix"]) / 3600 >= soft_limit:
    raise RuntimeError("GPU 账本不符或累计达到预算软停止点；保留停机余量，先报告。")
existing = {item.submission_id: item for item in client.list_jobs()}
if identifier not in existing:
    active = [key for key, info in existing.items() if not info.status.is_terminal()]
    if active:
        raise RuntimeError("专用 pool 上有其他活动作业：" + str(active))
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
deadline = time.monotonic() + 1800
while True:
    info = client.get_job_info(identifier)
    if info.status.is_terminal():
        break
    if 8 * (time.time() - clock["start_unix"]) / 3600 >= soft_limit:
        client.stop_job(identifier)
        raise RuntimeError("已达预算软停止点，停止本轮解码并先报告，禁止超过GPU预算。")
    if time.monotonic() > deadline:
        raise TimeoutError("单次解码超过30分钟，需核查资源预算。")
    time.sleep(20)
log = root / (attempt_tag + ".ray.log")
log.write_text(client.get_job_logs(identifier))
bf.copy(str(log), prefix + "/logs/" + log.name, overwrite=True)
timing = {
    "job": identifier,
    "status": str(info.status),
    "count": len(rows),
    "wall_s": (info.end_time - info.start_time) / 1000,
    "allocated_gpu_hours": 8 * (info.end_time - info.start_time) / 3600000,
}
timing_path = root / (attempt_tag + ".timing.json")
timing_path.write_text(json.dumps(timing, indent=2))
bf.copy(str(timing_path), prefix + "/logs/" + timing_path.name, overwrite=True)
if str(info.status) != "SUCCEEDED":
    raise RuntimeError("解码失败：" + str(info.status))
source = Path("/root/checkpoints/v2611_eval") / experiment / "val_data_gen/0.jsonl"
results = root / "results"
results.mkdir(exist_ok=True)
target = results / (tag + ".jsonl")
bf.copy(str(source), str(target), overwrite=True)
bf.copy(str(target), prefix + "/results/" + target.name, overwrite=True)
print(json.dumps(timing), flush=True)
