"""D2 中检/单 epoch 终检：merged checkpoint、600 s M2、双解码和冻结评分。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from d3_run import budget, child

CODE = Path("/root/code/verl")
ROOT = Path("/root/data/d123/d2")
BLOB = (
    "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/600s-next-20261219/line4-new-directions/d2/"
)


def main(args):
    root = ROOT / "lr1e6" if getattr(args, "lr1e6_rerun", False) else ROOT
    blob = BLOB + "lr1e6/" if getattr(args, "lr1e6_rerun", False) else BLOB
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Wrong pool")
    stop = json.loads((root / "train/stop.json").read_text())
    approved_s12 = args.quality_check_s12 and args.step == 12 and args.repeats == 1 and stop["reason"] == "KL"
    if stop["step"] != args.step or (stop["reason"] not in ("offline_evaluation", "complete") and not approved_s12):
        raise ValueError("Evaluation requires the requested complete training-stage receipt")
    directory = root / f"evaluation/s{args.step:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "complete.json"
    if marker.exists():
        raise FileExistsError("Evaluation already complete")
    model = root / f"exports/s{args.step:03d}"
    if not (model / "d2-export-complete.json").exists():
        child(
            [
                "nice",
                "-n",
                "19",
                sys.executable,
                str(CODE / "tools/diarization/d2_export.py"),
                "--checkpoint",
                str(root / f"train/global_step_{args.step}"),
                "--model",
                "/root/data/bmc/models/moss-10304d92",
                "--output",
                str(model),
            ],
            directory / "export.log",
            CUDA_VISIBLE_DEVICES="",
        )
    runs = []
    for repeat in range(1, args.repeats + 1):
        variant = "-lr1e6" if getattr(args, "lr1e6_rerun", False) else ""
        run = f"d2-rft{variant}-s{args.step:03d}-w600-m2vllm-r{repeat}-20261222"
        runs.append(run)
        decoded = directory / f"r{repeat}-complete.json"
        if decoded.exists():
            continue
        child(
            [
                sys.executable,
                str(CODE / "plugins/vibevoice_asr/experiments/diar_grpo_mwin/run_node.py"),
                run,
                "m1",
                "ami-dev,alimeeting-eval",
                "--window-seconds",
                "600",
                "--min-tail-seconds",
                "300",
            ],
            directory / f"r{repeat}-decode.log",
            MOSS_MODEL=str(model),
            SHARD_SEED=str(repeat),
            CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        )
        for dataset, expected in (("ami-dev", 18), ("alimeeting-eval", 8)):
            raw = [
                json.loads(line)
                for path in (Path("/root/data/mwin/results") / run / dataset).glob("w*/details.raw.jsonl")
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            if len(raw) != expected or len({row["id"] for row in raw}) != expected:
                raise ValueError("Incomplete decode coverage")
            child(
                [
                    sys.executable,
                    "-m",
                    "vibevoice_asr.moss.speaker_link",
                    f"/root/data/mwin/results/{run}/{dataset}/w*/details.raw.jsonl",
                    f"/root/data/lrl/link-m2/{run}/{dataset}",
                    "--campplus",
                    "/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt",
                    "--thresholds",
                    "0.4",
                ],
                directory / f"r{repeat}-{dataset}-link.log",
                CUDA_VISIBLE_DEVICES="0",
            )
        decoded.write_text(json.dumps({"run": run, "budget_gpu_h": budget()}) + "\n")
    child(
        [
            "nice",
            "-n",
            "19",
            "/root/data/wvote/score/venv/bin/python",
            "/root/data/wvote/score/score_m2.py",
            ",".join(runs),
            "ami-dev,alimeeting-eval",
            "--workers",
            "2",
            "--out",
            str(directory / "score"),
        ],
        directory / "score.log",
        CUDA_VISIBLE_DEVICES="",
    )
    marker.write_text(
        json.dumps({"step": args.step, "repeats": args.repeats, "runs": runs, "budget_gpu_h": budget()}, indent=2)
        + "\n"
    )
    subprocess.run(
        ["bbb", "sync", "--quiet", "--concurrency", "2", str(directory) + "/", blob + f"evaluation/s{args.step:03d}/"],
        check=True,
    )
    print("D2_EVALUATION_COMPLETE", marker.read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    parser.add_argument("--quality-check-s12", action="store_true", help="Researcher 批准的 s12 KL 停机后单次质量检查")
    parser.add_argument("--lr1e6-rerun", action="store_true")
    main(parser.parse_args())
