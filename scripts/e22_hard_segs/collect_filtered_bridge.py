import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import blobfile as bf
from ray.job_submission import JobSubmissionClient

from scripts.e22_hard_segs.bridge_complete import DESTINATION, SUBMISSION, WORK
from scripts.e22_hard_segs.bridge_audit import ENGLISH, LONG


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", required=True)
    arguments = parser.parse_args()
    root = Path("/root/checkpoints/v2611_eval") / SUBMISSION
    gate = json.loads((WORK / "dual" / "dual-scorer-bridge.json").read_text())["gate"]
    assert gate["complete"], "双口径完整评分未结束，不能按完整桥接归档"
    assert all((root / "val_data_gen" / source / "0.jsonl").is_file() for source in LONG + ENGLISH)
    uploads = {}
    sources = [(path, path.relative_to(WORK).as_posix()) for path in WORK.rglob("*") if path.is_file()]
    sources.extend((path, "val_data_gen/" + path.relative_to(root / "val_data_gen").as_posix())
                   for path in (root / "val_data_gen").rglob("*.jsonl"))
    for path, suffix in sources:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        bf.copy(str(path), DESTINATION + suffix, overwrite=True)
        uploads[suffix] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    client = JobSubmissionClient("http://localhost:8265")
    jobs = [{"submission_id": job.submission_id,
             "status": str(job.status).lower().rsplit(".", 1)[-1]} for job in client.list_jobs()]
    active = [job for job in jobs if job["status"] in ("pending", "running")]
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True).strip()
    assert not active, ("仍有活动 Ray job，不能暂停", active)
    assert not processes, ("仍有 GPU 进程，不能暂停", processes)
    proof = {"checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "pool": "e22-pilot-bridge-n1-critical", "node": arguments.node,
             "resume_utc": "2026-12-15T04:57:07.442Z", "jobs": jobs, "active_jobs": active,
             "gpu_compute_processes": processes, "uploads": uploads,
             "source_snapshot": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             "note_zh": "本证据只证明归档后无活动 Ray job/GPU 进程；暂停及 Pod 释放由本机另记。"}
    path = WORK / "clearance.json"
    path.write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    bf.copy(str(path), DESTINATION + path.name, overwrite=True)
    print(json.dumps({key: value for key, value in proof.items() if key != "uploads"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
