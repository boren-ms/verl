"""只读归档本任务作业状态、日志、有效配置与 checkpoint 元数据。"""

import gzip
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import blobfile as bf
from ray.job_submission import JobSubmissionClient

ROOT = Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
ARCHIVE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/long-history-20261215/analysis"
client = JobSubmissionClient("http://127.0.0.1:8265")
for variant in sys.argv[2:]:
    identifier = f"long-history-{variant.lower()}-20261215"
    info = vars(client.get_job_info(identifier))
    result = {
        key: info.get(key)
        for key in ("status", "message", "error_type", "start_time", "end_time", "driver_exit_code", "entrypoint")
    }
    result["job_id"] = identifier
    result["source_snapshot_now"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if info.get("start_time") and info.get("end_time"):
        result["job_seconds"] = (info["end_time"] - info["start_time"]) / 1000
        result["job_gpu_hours"] = result["job_seconds"] * 8 / 3600
    logs = client.get_job_logs(identifier)
    result["online_logged_metrics"] = {
        key: float(value)
        for key, value in re.findall(
            r"(val-core/[^\s:]+/p_err/mean@1|val-core/[^\s:]+/macro_p_err/mean@1):([\d.eE+-]+)", logs
        )
    }
    destination = ROOT / f"job-{variant}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    with gzip.open(ROOT / f"job-{variant}.log.gz", "wt") as stream:
        stream.write(logs)
    config = Path(f"/root/checkpoints/v2611_eval/{identifier}/effective_config.yaml")
    if config.exists():
        (ROOT / f"effective-{variant}.yaml").write_bytes(config.read_bytes())
    for path in (destination, ROOT / f"job-{variant}.log.gz", ROOT / f"effective-{variant}.yaml"):
        if path.exists():
            bf.copy(str(path), ARCHIVE + "/" + path.name, overwrite=True)
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)

checkpoint = "az://orngwus2cresco/data/boren/outputs/v2611/longform_asr/v2d_eurs_step1400_hf"
manifest = []
for path in sorted(bf.listdir(checkpoint)):
    uri = bf.join(checkpoint, path)
    if bf.isdir(uri):
        continue
    stat = bf.stat(uri)
    manifest.append({"path": uri, "bytes": stat.size, "md5": stat.md5, "mtime": stat.mtime})
destination = ROOT / "checkpoint-manifest.json"
destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)

frozen_root = Path(__file__).parent / "legacy_normalizer"
runtime = {
    "scorer_commit": "bbd5f52d3",
    "python": platform.python_version(),
    "dependencies": {
        package: importlib.metadata.version(package)
        for package in ("regex", "kaldialign", "rapidfuzz", "numpy", "transformers", "vllm", "ray", "torch")
    },
    "frozen_files": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(frozen_root.glob("*.py"))
    },
}
destination = ROOT / "scorer-runtime.json"
destination.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n")
bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)
