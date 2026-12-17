"""独立5 GPU h账本：0pods不计费，4.6 GPU h停止，02:00前未分配则交回。"""

import json
import os
import shlex
import subprocess
import time
from datetime import datetime

from reports.ls_urgent_sim.launch_gpu import BRIX, POOL, SCOPE, now, remote, run
from reports.ls_urgent_sim.phases import IDENTIFIER, PREFIX, ROOT

ADMISSION_END = datetime.fromisoformat("2026-12-17T02:00:00-08:00").timestamp()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    ledger = ROOT / "gpu_clock.json"
    if ledger.exists():
        raise ValueError("新账本已存在，禁止覆盖或重置；旧4 GPU h账本不参与本轮")
    first = run(BRIX + ["pools", "-a", *SCOPE, "-o", "json"], text=True, capture_output=True, timeout=25)
    pool = json.loads(first.stdout)[0]
    if not pool["spec"]["pause"] or pool["status"]["existing_pods"] or pool["status"]["scheduled_pods"]:
        raise ValueError("专用pool必须Paused/0pods才允许开始本轮")
    (ROOT / "pool_initial.json").write_text(first.stdout)
    clock = {
        "start_unix": time.time(),
        "start_pst": now(),
        "budget_gpu_hours": 5,
        "stop_gpu_hours": 4.6,
        "gpu_count": 8,
        "allocation_start_unix": None,
        "pool": POOL,
        "cluster": "prod-westus2-cw-6",
        "namespace": "boren",
        "old_ledger_used": False,
        "admission_deadline_pst": "2026-12-17T02:00:00-08:00",
    }
    ledger.write_text(json.dumps(clock, indent=2))
    stop_at = None

    def remaining():
        if stop_at is None:
            return 60
        left = stop_at - time.time()
        if left <= 0:
            raise TimeoutError("达到本轮4.6 GPU h停止线")
        return left

    try:
        run(BRIX + ["resume", *SCOPE], timeout=30)
        last_zero = time.time()
        while True:
            observed = run(BRIX + ["pools", "-a", *SCOPE, "-o", "json"], text=True, capture_output=True, timeout=20)
            (ROOT / "pool_admission.json").write_text(observed.stdout)
            current = json.loads(observed.stdout)[0]
            for key in ("name", "namespace", "cluster", "created_at", "workload"):
                if current[key] != pool[key]:
                    raise RuntimeError("pool身份变化，停止操作")
            if current["status"]["existing_pods"] or current["status"]["scheduled_pods"]:
                clock["allocation_start_unix"] = last_zero
                stop_at = last_zero + 4.6 * 3600 / 8
                clock["decode_stop_pst"] = datetime.fromtimestamp(
                    stop_at, datetime.now().astimezone().tzinfo
                ).isoformat()
                ledger.write_text(json.dumps(clock, indent=2))
                break
            last_zero = time.time()
            if last_zero >= ADMISSION_END:
                clock["reason"] = "02:00 PST仍未获得GPU"
                return
            print(now(), "0pods正常排队，本轮GPU计费0", flush=True)
            time.sleep(15)
        run(["bpush", POOL], env={**os.environ, "BRIX_AVAILABLE_CLUSTERS": "prod-westus2-cw-6"}, timeout=remaining())
        while True:
            try:
                remote("cd /root/code/verl && ray status", timeout=min(20, remaining()), text=True, capture_output=True)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                remaining()
                time.sleep(5)
        with (ROOT / "gpu_pods_ready.json").open("w") as stream:
            run(
                [
                    "kubectl",
                    "--context",
                    "prod-westus2-cw-6",
                    "-n",
                    "boren",
                    "get",
                    "pods",
                    "-l",
                    "experiment_name=" + POOL,
                    "-o",
                    "json",
                ],
                stdout=stream,
                timeout=20,
            )
        remote(
            "cd /root/code/verl && git rev-parse HEAD && ray status && ray job list && "
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader && "
            "uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio && "
            "PYTHONPATH=/root/code/verl:/root/code/verl/plugins/phimm/src python -u -m reports.ls_urgent_sim.gpu_retry",
            timeout=remaining(),
        )
        clock["reason"] = "六组完成"
    except subprocess.TimeoutExpired:
        clock["reason"] = "达到本轮4.6 GPU h停止线或单步资源操作超时"
        raise
    finally:
        # 不创建额外Ray driver，避免把检查进程自己误判成外部job。
        code = f"""import json,sys,blobfile as bf
from pathlib import Path
from ray.job_submission import JobSubmissionClient
c=JobSubmissionClient('http://127.0.0.1:9209')
key={IDENTIFIER!r}
jobs=c.list_jobs()
other=[j.submission_id or j.job_id for j in jobs if not j.status.is_terminal() and j.submission_id!=key]
print('LS_STOP_BLOCKED' if other else 'LS_STOP_ALLOWED',other,flush=True)
if other: sys.exit(42)
if any(j.submission_id==key for j in jobs):
 p=Path({str(ROOT)!r});p.mkdir(parents=True,exist_ok=True)
 (p/'last_ray.log').write_text(c.get_job_logs(key))
 bf.copy(str(p/'last_ray.log'),{PREFIX!r}+'/last_ray.log',overwrite=True)
 info=c.get_job_info(key)
 (p/'last_job.json').write_text(json.dumps({{'status':str(info.status),'start_ms':info.start_time,'end_ms':info.end_time}},indent=2))
 bf.copy(str(p/'last_job.json'),{PREFIX!r}+'/last_job.json',overwrite=True)
 if not info.status.is_terminal(): c.stop_job(key)
"""
        if clock["allocation_start_unix"] is not None:
            try:
                checked = remote("python -c " + shlex.quote(code), timeout=30, text=True, capture_output=True)
                print(checked.stdout, flush=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                details = str(error) + "\n" + str(error.stdout) + "\n" + str(error.stderr)
                (ROOT / "stop_check_error.txt").write_text(details)
                if "LS_STOP_BLOCKED" in str(error.stdout):
                    raise RuntimeError("检测到非本任务活动job，禁止暂停pool") from error
        run(BRIX + ["pause", *SCOPE], timeout=30)
        for attempt in range(8):
            state = run(BRIX + ["pools", "-a", *SCOPE, "-o", "json"], text=True, capture_output=True, timeout=6)
            p = json.loads(state.stdout)[0]
            if p["spec"]["pause"] and not p["status"]["existing_pods"] and not p["status"]["scheduled_pods"]:
                (ROOT / "pool_final_paused.json").write_text(state.stdout)
                clock.update(end_unix=time.time(), end_pst=now())
                start = clock["allocation_start_unix"]
                clock["gpu_hours_upper_bound"] = 8 * (clock["end_unix"] - start) / 3600 if start is not None else 0
                ledger.write_text(json.dumps(clock, indent=2))
                print("本轮累计GPU h", clock["gpu_hours_upper_bound"], flush=True)
                break
            time.sleep(2)
        else:
            raise RuntimeError("本轮pool未核验Paused/0pods")
        for name in ("gpu_clock.json", "pool_initial.json", "pool_final_paused.json", "gpu_pods_ready.json"):
            if (ROOT / name).exists():
                run(["bbb", "cp", "-f", str(ROOT / name), PREFIX + "/" + name], timeout=25)


if __name__ == "__main__":
    main()
