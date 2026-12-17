"""本地资源账本：恢复专用8 GPU pool，最多4 GPU h，并在退出时核验Paused。"""

import argparse
import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

POOL = "seed-s3v2-enus-n1-critical"
ROOT = Path("/tmp/ls_urgent_sim/step1")
BRIX = ["picker", "brix"]
SCOPE = ["-c", "prod-westus2-cw-6", "-n", "boren", POOL]
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"


def now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()


def run(arguments, **kwargs):
    print(now(), shlex.join(arguments), flush=True)
    return subprocess.run(arguments, check=True, **kwargs)


def remote(command, **kwargs):
    return run(BRIX + ["ssh"] + SCOPE + ["--", "bash -l -c " + shlex.quote(command)], **kwargs)


def main(continue_existing=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    clock_path = ROOT / "gpu_clock.json"
    prior = json.loads(clock_path.read_text()) if clock_path.exists() else None
    if prior and not continue_existing:
        raise RuntimeError("账本已存在，禁止重置4 GPU h预算")
    charged = prior["gpu_hours_upper_bound"] if prior else 0
    if charged >= 4:
        raise RuntimeError("既有账本已耗尽4 GPU h预算")
    initial = run(BRIX + ["pools", "-a"] + SCOPE + ["-o", "json"], text=True, capture_output=True)
    record = json.loads(initial.stdout)[0]
    if not record["spec"]["pause"] or record["status"]["existing_pods"]:
        raise RuntimeError("专用pool不是Paused且0pods，禁止自动占用")
    (ROOT / "pool_initial.json").write_text(initial.stdout)
    clock = {
        "start_unix": time.time(),
        "start_pst": now(),
        "gpu_count": 8,
        "budget_gpu_hours": 4,
        "pool": POOL,
        "cluster": "prod-westus2-cw-6",
        "namespace": "boren",
        "prior_gpu_hours_upper_bound": charged,
        "prior_attempts": ([prior] if prior else []),
        "allocation_start_unix": None,
    }
    clock_path.write_text(json.dumps(clock, indent=2))
    deadline = None

    def remaining(reserve=0):
        if deadline is None:
            return 60
        seconds = deadline - time.time() - reserve
        if seconds <= 0:
            raise TimeoutError("达到4 GPU h预算停机保留线")
        return seconds

    try:
        run(BRIX + ["resume"] + SCOPE, timeout=remaining(150))
        # 0pods的正常调度排队不消耗GPU；从上次确认0pods时起保守计费。
        last_zero_pods = clock["start_unix"]
        while True:
            state = run(BRIX + ["pools", "-a"] + SCOPE + ["-o", "json"], text=True, capture_output=True, timeout=20)
            (ROOT / "pool_admission.json").write_text(state.stdout)
            observed = json.loads(state.stdout)[0]
            if observed["status"]["existing_pods"] or observed["status"]["scheduled_pods"]:
                clock["allocation_start_unix"] = last_zero_pods
                deadline = last_zero_pods + (4 - charged) * 3600 / 8
                clock_path.write_text(json.dumps(clock, indent=2))
                break
            last_zero_pods = time.time()
            print(now(), "正常等待调度，0pods；GPU预算未增加", flush=True)
            time.sleep(15)
        run(["bpush", POOL], env={**os.environ, "BRIX_AVAILABLE_CLUSTERS": "prod-westus2-cw-6"}, timeout=remaining(150))
        for attempt in range(60):
            try:
                remote("cd /root/code/verl && ray status", timeout=min(20, remaining(150)))
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 59:
                    raise
                time.sleep(5)
        with (ROOT / "gpu_pods_ready.json").open("w") as evidence:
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
                stdout=evidence,
                timeout=20,
            )
        remote(
            "cd /root/code/verl && git rev-parse HEAD && ray status && ray job list && "
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader && "
            "uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio && "
            "python -u reports/ls_urgent_sim/gpu.py",
            timeout=remaining(150),
        )
    finally:
        # 超时只停止本轮精确ID，禁止匹配/停止其他人的作业。
        stop = (
            "import ray,sys; from ray.job_submission import JobSubmissionClient; "
            "ray.init(address='auto',log_to_driver=False); "
            "own=ray.get_runtime_context().get_job_id(); own=own.hex() if hasattr(own,'hex') else str(own); "
            "c=JobSubmissionClient('http://'+ray._private.worker.global_worker.node.address_info['webui_url']); "
            "jobs={j.submission_id or j.job_id:j for j in c.list_jobs()}; "
            "key='ls-urgent-step1-seed-six-groups-20261216'; "
            "other=[k for k,j in jobs.items() if not j.status.is_terminal() and k not in (key,own)]; "
            "print({'unexpected_active_jobs':other}); "
            "print('LS_STOP_BLOCKED') if other else None; "
            "sys.exit(42) if other else None; "
            "c.stop_job(key) if key in jobs and not jobs[key].status.is_terminal() else None; "
            "ray.shutdown()"
        )
        try:
            result = remote("python -c " + shlex.quote(stop), timeout=40, text=True, capture_output=True)
            print(result.stdout, flush=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if isinstance(error, subprocess.CalledProcessError) and "LS_STOP_BLOCKED" in (error.stdout or ""):
                raise RuntimeError("出现非本任务活动job，禁止暂停整个pool") from error
            # 启动失败时可能尚无Ray；保存错误后仍回收本轮专用资源。
            (ROOT / "stop_check_error.txt").write_text(
                now() + " 停止检查失败\n" + str(error) + "\n" + str(error.stdout) + "\n" + str(error.stderr)
            )
        run(BRIX + ["pause"] + SCOPE, timeout=70)
        for attempt in range(12):
            paused = run(BRIX + ["pools", "-a"] + SCOPE + ["-o", "json"], text=True, capture_output=True, timeout=15)
            resource = json.loads(paused.stdout)[0]
            if resource["spec"]["pause"] and resource["status"]["existing_pods"] == 0:
                (ROOT / "pool_final_paused.json").write_text(paused.stdout)
                clock.update(end_unix=time.time(), end_pst=now())
                allocation_start = clock["allocation_start_unix"]
                clock["gpu_hours_upper_bound"] = charged + (
                    8 * (clock["end_unix"] - allocation_start) / 3600 if allocation_start else 0
                )
                clock_path.write_text(json.dumps(clock, indent=2))
                break
            time.sleep(3)
        else:
            raise RuntimeError("暂停请求已提交，但未核验Paused且0pods")
        for filename in ("gpu_clock.json", "pool_initial.json", "pool_final_paused.json"):
            run(["bbb", "cp", "-f", str(ROOT / filename), PREFIX + "/" + filename], timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-existing", action="store_true", help="保留既有计费，使用剩余预算恢复失败的启动")
    args = parser.parse_args()
    main(args.continue_existing)
