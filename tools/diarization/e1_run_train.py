"""E1分阶段八卡训练，s25质量保护只允许显式通过后继续。"""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path("/root/data/e123/e1")
BLOB = (
    "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/600s-next-20261219/line5-other-methods/e1/"
)
STAGES = (25, 50, 100, 221)
SAVE_BUDGET = 46.0
STOP_BUDGET = 48.0


def budget():
    value = json.loads((ROOT.parent / "budget-limit.json").read_text())
    return value["prior_gpu_h"] + 8 * (time.time() - value["allocation_epoch"]) / 3600


def validate_resume(directory, step):
    import torch

    checkpoint = directory / f"global_step_{step}"
    for prefix in ("model", "optim", "extra_state"):
        for rank in range(8):
            path = checkpoint / f"{prefix}_world_size_8_rank_{rank}.pt"
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Incomplete checkpoint: {path}")
    for rank in range(8):
        state = torch.load(checkpoint / f"data_{rank}.pt", map_location="cpu", weights_only=False)
        yielded = state.get("_num_yielded")
        if yielded is None:
            yielded = state["_snapshot"]["_snapshot_step"] + state["_steps_since_snapshot"]
        if yielded != step:
            raise ValueError(f"Wrong s{step} DataLoader cursor on rank {rank}: {yielded}")


def resume_step(directory, pause_at):
    marker = directory / "stop.json"
    tracker = directory / "latest_checkpointed_iteration.txt"
    step = int(tracker.read_text()) if tracker.exists() else 0
    previous = json.loads(marker.read_text()) if marker.exists() else None
    if pause_at not in STAGES and not (0 < step == pause_at <= 221 and step % 25 == 0):
        raise ValueError("Invalid evaluation boundary or checkpoint receipt recovery step")
    if previous and previous["reason"] in ("budget", "complete"):
        raise ValueError("Cannot resume completed/budget-stopped E1")
    if step and (not previous or previous["step"] != step) and pause_at != step:
        raise ValueError("Missing boundary receipt: reconstruct at committed step before advancing")
    if step > pause_at:
        raise ValueError("Requested stage precedes committed checkpoint")
    if pause_at != step and pause_at != next((boundary for boundary in STAGES if boundary > step), None):
        raise ValueError("Cannot skip mandatory s25/s50/s100 evaluation boundaries")
    if pause_at > 25:
        guard = json.loads((ROOT / "evaluation/s025/quality-guard.json").read_text())
        if guard["step"] != 25 or guard["stop"] is not False:
            raise ValueError("Cannot advance beyond failed/unverified s25 quality guard")
    if (directory / "checkpoint-writing.json").exists():
        raise ValueError("Prior checkpoint write incomplete; inspect before recovery")
    for boundary in (50, 100):
        if boundary <= step and pause_at > step:
            receipt = json.loads((ROOT / f"evaluation/s{boundary:03d}/complete.json").read_text())
            if (
                receipt.get("step") != boundary
                or receipt.get("decodes") != 2
                or sorted(receipt.get("datasets", [])) != ["alimeeting-eval", "ami-dev"]
            ):
                raise ValueError(f"Missing two-dataset double-decode receipt at s{boundary}")
    if step:
        validate_resume(directory, step)
    return step


def verify_remote_step(step):
    import blobfile as bf

    tracker = BLOB + "checkpoints/latest_checkpointed_iteration.txt"
    remote_step = 0
    if bf.exists(tracker):
        with bf.BlobFile(tracker, "r") as stream:
            remote_step = int(stream.read().strip())
    if remote_step != step:
        raise ValueError(
            f"Local/Blob committed steps differ: {step}/{remote_step}; restore the complete explicit "
            "checkpoint, tracker, stage receipt and evaluation receipts before retrying"
        )


def verify_guard(now=None):
    now = time.time() if now is None else now
    receipt = json.loads((ROOT.parent / "guard-ready.json").read_text())
    allocation = json.loads((ROOT.parent / "budget-limit.json").read_text())
    if (
        receipt.get("pool") != "diar-d123-n1-critical"
        or receipt.get("pod_uid") != allocation.get("pod_uid")
        or not receipt.get("pod_uid")
        or receipt.get("terminal_pause_verified") is not True
        or receipt.get("active_job_preserved") is not True
        or not now < receipt.get("lease_expires_epoch", 0) <= now + 900
        or receipt.get("idle_pause_seconds", 1201) > 960
    ):
        raise ValueError("Verified current-pod terminal-pause guard and <=15min lease required")
    if budget() >= SAVE_BUDGET:
        raise ValueError("Insufficient budget to start another training stage")


def stop_outside_checkpoint(process, directory):
    # 与rank0保存端共用锁；持锁至子进程退出，避免检查marker后立刻开始保存的竞态。
    with (directory / "checkpoint.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if (directory / "checkpoint-writing.json").exists():
            return False
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)
    return True


def main(args):
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Refuse to run on another pool")
    approved = json.loads((ROOT / "precheck-ready.json").read_text())
    targets = ROOT / "train.gold.jsonl"
    if not approved["ready"] or hashlib.sha256(targets.read_bytes()).hexdigest() != approved["targets_sha256"]:
        raise ValueError("Gold precheck/target fingerprint barrier missing")
    directory = ROOT / "train"
    directory.mkdir(parents=True, exist_ok=True)
    step = resume_step(directory, args.pause_at)
    verify_remote_step(step)
    verify_guard()
    run = "e1-gold-r64-lr1e5-seed0-20261222"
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
        str(CODE / "tools/diarization/e1_sft.py"),
        "--targets",
        str(targets),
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
        "--expected-resume-step",
        str(step),
    ]
    if step:
        command.extend(("--resume", str(directory / f"global_step_{step}")))
    process = subprocess.Popen(command, env=env, cwd=CODE, start_new_session=True)
    while process.poll() is None:
        used = budget()
        if used >= SAVE_BUDGET:
            (directory / "budget-stop-request.json").write_text(json.dumps({"gpu_h": budget()}) + "\n")
        if used >= STOP_BUDGET and stop_outside_checkpoint(process, directory):
            (directory / "budget-abort.json").write_text(
                json.dumps({"gpu_h": budget(), "checkpoint_write_active": False, "previous_checkpoint_preserved": True})
                + "\n"
            )
            raise RuntimeError("Budget abort outside checkpoint; external terminal guard must release pool")
        time.sleep(2)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    marker = directory / "stop.json"
    if not marker.is_file():
        raise ValueError("Trainer returned without checkpoint/stop receipt")
    print("E1_STAGE_COMPLETE", marker.read_text(), flush=True)
    for path in directory.iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl", ".yaml", ".txt"):
            subprocess.run(["bbb", "cp", "--quiet", str(path), BLOB + "train/" + path.name], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause-at", type=int, required=True)
    main(parser.parse_args())
