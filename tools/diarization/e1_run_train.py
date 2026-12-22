"""E1分阶段八卡训练，s25质量保护只允许显式通过后继续。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path("/root/data/e123/e1")
BLOB = (
    "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/600s-next-20261219/line5-other-methods/e1/"
)


def budget():
    value = json.loads(Path("/root/data/e123/budget-limit.json").read_text())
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
    if previous and previous["reason"] in ("budget", "complete"):
        raise ValueError("Cannot resume completed/budget-stopped E1")
    if step and (not previous or previous["step"] != step) and pause_at != step:
        raise ValueError("Missing boundary receipt: reconstruct at committed step before advancing")
    if step > pause_at:
        raise ValueError("Requested stage precedes committed checkpoint")
    if pause_at > 25:
        guard = json.loads((ROOT / "evaluation/s025/quality-guard.json").read_text())
        if guard["step"] != 25 or guard["stop"] is not False:
            raise ValueError("Cannot advance beyond failed/unverified s25 quality guard")
    if (directory / "checkpoint-writing.json").exists():
        raise ValueError("Prior checkpoint write incomplete; inspect before recovery")
    if step:
        validate_resume(directory, step)
    return step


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
    process = subprocess.Popen(command, env=env, cwd=CODE, start_new_session=True)
    while process.poll() is None:
        if budget() >= 49.5:
            (directory / "budget-stop-request.json").write_text(json.dumps({"gpu_h": budget()}) + "\n")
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
    parser.add_argument("--pause-at", type=int, choices=(25, 50, 100, 221), required=True)
    main(parser.parse_args())
