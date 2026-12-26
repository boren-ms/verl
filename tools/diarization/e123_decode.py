"""E线固定600s M2+loop-guard GPU解码；CPU评分在借用pod另行执行。"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from e123_prepare import BASE, LINE, ROOT

CODE = Path(__file__).resolve().parents[2]


def used_budget():
    allocation = json.loads((ROOT / "budget-limit.json").read_text())
    return allocation["prior_gpu_h"] + 8 * (time.time() - allocation["allocation_epoch"]) / 3600


def run(command, env):
    if used_budget() >= 46:
        raise RuntimeError("Budget reserve reached before another inference command")
    process = subprocess.Popen(command, env=env, cwd=CODE, start_new_session=True)
    while process.poll() is None:
        if used_budget() >= 48:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
            raise RuntimeError("Inference budget stop; no checkpoint is being written")
        time.sleep(2)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def main(args):
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Refuse to decode on another pool")
    if args.model == "seed":
        model = Path("/root/data/bmc/models/moss-10304d92")
    elif args.model == "r2a300":
        model = ROOT / "models/r2a300"
        run(
            [
                "bbb",
                "sync",
                "--quiet",
                "--concurrency",
                "4",
                BASE + "/diar-grpo-mwin/600s-next-20261219/line2-rl-v2/export/v2-s442-20261219-r2a-s300/",
                str(model) + "/",
            ],
            dict(os.environ),
        )
    else:
        model = Path(args.model)
    env = {
        **os.environ,
        "MOSS_MODEL": str(model),
        "SHARD_SEED": str(args.repeat),
        "MOSS_TD_MAX_AUDIO_S": "960",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_CACHE_ROOT": str(ROOT / f"vllm-cache/{args.run}"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": f"{CODE}/plugins/vibevoice_asr/src:{CODE}/plugins/phimm/src:{CODE}:"
        "/root/data/bmc/MOSS-Transcribe-Diarize",
    }
    if os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION"):
        raise ValueError("Insecure serialization must not be enabled")
    run(
        [
            sys.executable,
            str(CODE / "plugins/vibevoice_asr/experiments/diar_grpo_mwin/run_node.py"),
            args.run,
            "m1",
            "ami-dev,alimeeting-eval",
            "--window-seconds",
            "600",
            "--min-tail-seconds",
            "300",
            "--window-offset-seconds",
            str(args.offset),
            "--loop-guard",
        ],
        env,
    )
    for dataset in ("ami-dev", "alimeeting-eval"):
        directory = ROOT / "link-m2" / args.run / dataset
        raw = f"/root/data/mwin/results/{args.run}/{dataset}/w*/details.raw.jsonl"
        run(
            [
                sys.executable,
                "-m",
                "vibevoice_asr.moss.speaker_link",
                raw,
                str(directory),
                "--campplus",
                "/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt",
                "--thresholds",
                "0.4",
                "--device",
                "cuda",
            ],
            {**env, "CUDA_VISIBLE_DEVICES": "0"},
        )
        run(["bbb", "sync", "--quiet", str(directory) + "/", LINE + f"/link-m2/{args.run}/{dataset}/"], env)
    print("E123_DECODE_COMPLETE", args.run, "gpu_h", used_budget(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default="seed")
    parser.add_argument("--offset", type=int, choices=(0, 200, 400), default=0)
    parser.add_argument("--repeat", type=int, choices=(1, 2), default=1)
    main(parser.parse_args())
