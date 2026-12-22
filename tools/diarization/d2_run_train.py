"""本任务独立八卡 pool 的单阶段 SFT，供 smoke、中检和精确恢复使用。"""

import argparse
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
    return state["prior_gpu_h"] + 8 * (time.time() - state["allocation_epoch"]) / 3600


def supervise(process, directory, marker):
    while process.poll() is None:
        if budget() >= 60 and not (directory / "checkpoint-writing.json").exists():
            # 到实际预算即停；唯有正在同步发布的 checkpoint 必须等待完成。
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            tracker = directory / "latest_checkpointed_iteration.txt"
            step = int(tracker.read_text()) if tracker.exists() else 0
            marker.write_text(
                json.dumps(
                    {
                        "step": step,
                        "reason": "budget",
                        "budget/gpu_h": budget(),
                        "step_scope": "最后完整 checkpoint；未存盘更新不计作可恢复步骤",
                    }
                )
                + "\n"
            )
            return True
        time.sleep(2)
    return False


def main(args):
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Wrong pool")
    if not (ROOT / "sampling-complete.json").is_file():
        raise ValueError("Sampling coverage barrier missing")
    summary = json.loads((ROOT / "selection/summary.json").read_text())
    if summary["retained"] < 400 or not summary["training_allowed"]:
        raise ValueError("Fewer than 400 retained windows: report before training")
    run = "d2-rft-seed0-20261222"
    directory = ROOT / "train"
    directory.mkdir(exist_ok=True)
    marker = directory / "stop.json"
    if marker.is_file():
        previous = json.loads(marker.read_text())
        if previous["reason"] in ("KL", "budget", "complete"):
            raise ValueError(f"Cannot resume a stopped/completed run: {previous['reason']}")
        if previous["step"] >= args.pause_at:
            raise ValueError("Resume pause step does not advance")
        marker.rename(directory / f"stop-s{previous['step']:03d}.json")
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "MOSS_TD_MAX_AUDIO_S": "960",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_RUN_ID": run,
        "WANDB_RESUME": "allow",
        "PYTHONPATH": f"{CODE}/tools/diarization:{CODE}/plugins/vibevoice_asr/src:"
        f"{CODE}/plugins/phimm/src:{CODE}:/root/data/bmc/MOSS-Transcribe-Diarize",
    }
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=8",
        str(CODE / "tools/diarization/d2_sft.py"),
        "--targets",
        str(ROOT / "selection/retained.jsonl"),
        "--v2-config",
        str(ROOT / "v2-launch.json"),
        "--model",
        "/root/data/bmc/models/moss-10304d92",
        "--output",
        str(directory),
        "--remote",
        BLOB + "checkpoints",
        "--run",
        run,
        "--pause-at",
        str(args.pause_at),
    ]
    if (directory / "checkpoint-writing.json").exists():
        raise ValueError("Unfinished prior checkpoint requires inspection")
    process = subprocess.Popen(command, env=env, cwd=CODE, start_new_session=True)
    budget_stopped = supervise(process, directory, marker)
    if process.returncode and not budget_stopped:
        raise subprocess.CalledProcessError(process.returncode, command)
    if not marker.is_file():
        raise ValueError("Trainer returned without a stop/checkpoint receipt")
    print("D2_STAGE_COMPLETE", marker.read_text(), flush=True)
    # checkpoint 已由 native handler 持久化；这里只补日志，避免再次上传全部 shards。
    for path in directory.iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl", ".yaml", ".txt"):
            subprocess.run(["bbb", "cp", "--quiet", str(path), BLOB + "train/" + path.name], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause-at", type=int, required=True)
    main(parser.parse_args())
