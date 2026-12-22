"""D3 完成后，在本任务 1×8 pool 全量采样，含实际预算与失败守卫。"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path("/root/code/verl")
ROOT = Path("/root/data/d123/d2")
BLOB = (
    "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/600s-next-20261219/line4-new-directions/d2/"
)


def budget():
    state = json.loads(Path("/root/data/d123/budget-limit.json").read_text())
    used = state["prior_gpu_h"] + 8 * (time.time() - state["allocation_epoch"]) / 3600
    if used >= 60:
        raise RuntimeError(f"本轮实际达到 60 GPU·h：{used:.4f}")
    return used


def backup():
    samples = ROOT / "samples"
    if samples.exists():
        subprocess.run(
            ["bbb", "sync", "--quiet", "--concurrency", "2", str(samples) + "/", BLOB + "samples/"], check=True
        )
    for path in [*ROOT.glob("sample-*.log"), ROOT / "sampling-complete.json"]:
        if path.is_file():
            subprocess.run(["bbb", "cp", "--quiet", str(path), BLOB + path.name], check=True)


def main():
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Wrong pool")
    if not Path("/root/data/d123/d3/complete.json").exists():
        raise ValueError("D3 未完成，不在失败后静默启动下一阶段")
    if not Path("/root/data/d123/d3/seed-complete.json").exists():
        # 在同一个已获配 pool 上补齐同 runtime seed 对照，随后立即采样。
        subprocess.run([sys.executable, "-u", str(CODE / "tools/diarization/d3_run.py"), "--seed-only"], check=True)
    if (ROOT / "sampling-complete.json").exists():
        raise FileExistsError("Sampling already complete")
    ROOT.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "VLLM_PLUGINS": "moss_td",
        "MOSS_TD_MAX_AUDIO_S": "960",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": f"{CODE}/plugins/vibevoice_asr/src:{CODE}/plugins/phimm/src:{CODE}"
        ":/root/data/bmc/MOSS-Transcribe-Diarize",
    }
    processes, logs = [], []
    try:
        print("D2_SAMPLING_START", budget(), flush=True)
        for shard in range(8):
            log = (ROOT / f"sample-{shard}.log").open("a")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(CODE / "tools/diarization/d2_sample.py"),
                        "--data",
                        "/root/data/r4/data/train.win600.v2.jsonl",
                        "--out",
                        str(ROOT / "samples"),
                        "--model",
                        "/root/data/bmc/models/moss-10304d92",
                        "--shard",
                        str(shard),
                    ],
                    env={**env, "CUDA_VISIBLE_DEVICES": str(shard)},
                    cwd=CODE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        last_backup = time.monotonic()
        while any(process.poll() is None for process in processes):
            budget()
            failed = [(i, process.returncode) for i, process in enumerate(processes) if process.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Sampling shard failed: {failed}")
            if time.monotonic() - last_backup > 600:
                backup()
                last_backup = time.monotonic()
            time.sleep(5)
        if any(process.returncode for process in processes):
            raise RuntimeError("Final sampling shard failed")
        records = [json.loads((ROOT / f"samples/sample-{i}.done").read_text()) for i in range(8)]
        if (
            sum(record["windows"] for record in records) != 1768
            or sum(record["candidates"] for record in records) != 1768 * 9
        ):
            raise ValueError("Final data coverage mismatch")
        (ROOT / "sampling-complete.json").write_text(
            json.dumps({"shards": records, "budget_gpu_h": budget()}, indent=2) + "\n"
        )
        print("D2_SAMPLING_COMPLETE", budget(), flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()
        backup()


if __name__ == "__main__":
    main()
