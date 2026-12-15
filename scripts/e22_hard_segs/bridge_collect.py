import datetime
import json
import subprocess
import urllib.request
from pathlib import Path

from scripts.e22_hard_segs.bridge_run import WORK, publish


def main():
    with urllib.request.urlopen("http://localhost:8265/api/jobs/") as response:
        raw_jobs = json.load(response)
    jobs = [{key: value.get(key) for key in ("submission_id", "job_id", "status", "start_time", "end_time")}
            for value in raw_jobs]
    active = [job for job in jobs if str(job["status"]).lower() in ("pending", "running")]
    gpu_processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True).strip()
    assert not active, ("仍有活动Ray job，禁止暂停", active)
    assert not gpu_processes, ("仍有GPU进程，禁止暂停", gpu_processes)
    experiments = Path("/root/checkpoints/v2611_eval")
    for label, experiment in (("step0", "e22-bridge-step0-20261215"), ("hard", "e22-bridge-hard-20261215-r1"),
                              ("segments", "e22-bridge-segments-20261215")):
        source = experiments / experiment / "effective_config.yaml"
        if source.exists():
            target = WORK / (label + "-effective-config.yaml")
            target.write_bytes(source.read_bytes())
            publish(target)
    for name in ("tests.log", "status.json"):
        if (WORK / name).exists():
            publish(WORK / name)
    for path in WORK.glob("e22-bridge-*.log"):
        publish(path)
    proof = {"checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "pool": "e22-pilot-bridge-n1-critical", "node": "dh110-r105-node-02",
             "pool_budget_start_utc": "2026-12-15T03:02:03Z", "jobs": jobs,
             "active_jobs": active, "gpu_compute_processes": gpu_processes,
             "source_snapshot": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             "note_zh": "此证据只证明暂停前无活动job和GPU计算进程；暂停及Pod释放时间须由本机另记。"}
    target = WORK / "clearance.json"
    target.write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    publish(target)
    print(json.dumps(proof, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
