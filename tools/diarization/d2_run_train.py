"""本任务独立八卡 pool 的单阶段 SFT，供 smoke、中检和精确恢复使用。"""

import argparse
import json
import os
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
        if budget() >= 60:
            # 只请求停止；rank 0 在共同 step 边界广播并保存完整状态。
            # 初始化、前后向和 checkpoint 发布均不得由父进程异步强杀。
            (directory / "budget-stop-request.json").write_text(json.dumps({"budget/gpu_h": budget()}) + "\n")
        time.sleep(2)


def validate_s5_resume(directory):
    """仅用于 Researcher 批准的 s5 KL 例外，验证完整状态及五批 DataLoader 游标。"""
    import torch

    checkpoint = directory / "global_step_5"
    if int((directory / "latest_checkpointed_iteration.txt").read_text()) != 5:
        raise ValueError("s5 resume requires tracker=5")
    for prefix in ("model", "optim", "extra_state"):
        for rank in range(8):
            path = checkpoint / f"{prefix}_world_size_8_rank_{rank}.pt"
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Incomplete s5 checkpoint: {path.name}")
    for rank in range(8):
        state = torch.load(checkpoint / f"data_{rank}.pt", map_location="cpu", weights_only=False)
        yielded = state.get("_num_yielded")
        if yielded is None:
            yielded = state["_snapshot"]["_snapshot_step"] + state["_steps_since_snapshot"]
        if yielded != 5:
            raise ValueError(f"s5 DataLoader cursor is not 5 on rank {rank}: {yielded}")


def main(args):
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Wrong pool")
    if not (ROOT / "sampling-complete.json").is_file():
        raise ValueError("Sampling coverage barrier missing")
    summary = json.loads((ROOT / "selection/summary.json").read_text())
    if summary["retained"] < 400 or not summary["training_allowed"]:
        raise ValueError("Fewer than 400 retained windows: report before training")
    run = "d2-rft-seed0-20261222"
    rerun = getattr(args, "lr1e6_rerun", False)
    stage_root = ROOT / "lr1e6" if rerun else ROOT
    stage_blob = BLOB + "lr1e6/" if rerun else BLOB
    directory = stage_root / "train"
    directory.mkdir(parents=True, exist_ok=True)
    if rerun:
        run += "-lr1e6"
        quality = json.loads((ROOT / "analysis/s012/comparisons.json").read_text())
        if quality["step"] != 12 or quality["quality_guard"]["stop"] is not False:
            raise ValueError("lr1e-6 rerun requires passed s12 quality guard")
        if not (directory / "stop.json").exists():
            if args.pause_at != 25:
                raise ValueError("lr1e-6 first stage must stop at s25")
            source = ROOT / "train/global_step_5"
            if not (directory / "global_step_5").exists():
                (directory / "global_step_5").symlink_to(source, target_is_directory=True)
            tracker = directory / "latest_checkpointed_iteration.txt"
            if not tracker.exists():
                tracker.write_text("5\n")
            validate_s5_resume(directory)
    marker = directory / "stop.json"
    if marker.is_file():
        previous = json.loads(marker.read_text())
        if previous["reason"] in ("KL", "budget", "complete"):
            if not (
                args.resume_kl_s5
                and args.pause_at == 25
                and previous["reason"] == "KL"
                and previous["step"] == 5
                and previous["train/seed_KL"] < 2e-2
            ):
                raise ValueError(f"Cannot resume a stopped/completed run: {previous['reason']}")
            validate_s5_resume(directory)
        if previous["step"] >= args.pause_at:
            raise ValueError("Resume pause step does not advance")
        # 保留当前门禁，直到 trainer 发布新的完整 checkpoint 回执。
        # 预检或 Popen 失败不得让下次普通重试绕过 KL 停机限制。
        (directory / f"stop-s{previous['step']:03d}.json").write_text(marker.read_text())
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
        stage_blob + "checkpoints",
        "--run",
        run,
        "--pause-at",
        str(args.pause_at),
    ]
    if (directory / "checkpoint-writing.json").exists():
        raise ValueError("Unfinished prior checkpoint requires inspection")
    if args.resume_kl_s5:
        command.extend(["--expected-resume-step", "5"])
    if rerun:
        command.append("--lr1e6-rerun")
        if not marker.exists():
            command.extend(["--expected-resume-step", "5"])
    process = subprocess.Popen(command, env=env, cwd=CODE, start_new_session=True)
    supervise(process, directory, marker)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    if not marker.is_file():
        raise ValueError("Trainer returned without a stop/checkpoint receipt")
    print("D2_STAGE_COMPLETE", marker.read_text(), flush=True)
    # checkpoint 已由 native handler 持久化；这里只补日志，避免再次上传全部 shards。
    for path in directory.iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl", ".yaml", ".txt"):
            subprocess.run(["bbb", "cp", "--quiet", str(path), stage_blob + "train/" + path.name], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause-at", type=int, required=True)
    parser.add_argument("--resume-kl-s5", action="store_true")
    parser.add_argument("--lr1e6-rerun", action="store_true")
    main(parser.parse_args())
