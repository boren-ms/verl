"""本任务独立 pool 的 D3 三个 arm、双解码、M2 与冻结评分。"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CODE = Path("/root/code/verl")
ROOT = Path("/root/data/d123/d3")
BLOB = (
    "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/600s-next-20261219/line4-new-directions/d3/"
)
ROOT.mkdir(parents=True, exist_ok=True)
ENV = {
    **os.environ,
    "TZ": "America/Los_Angeles",
    "MOSS_TD_MAX_AUDIO_S": "960",
    "PYTHONPATH": (
        f"{CODE}/plugins/vibevoice_asr/src:{CODE}/plugins/phimm/src:{CODE}:/root/data/bmc/MOSS-Transcribe-Diarize"
    ),
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "L1_CODE": str(CODE),
}


def event(kind, **values):
    value = {"pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(), "kind": kind, **values}
    with (ROOT / "events.jsonl").open("a") as output:
        output.write(json.dumps(value, ensure_ascii=False) + "\n")
    print(json.dumps(value, ensure_ascii=False), flush=True)


def budget():
    state = json.loads(Path("/root/data/d123/budget-limit.json").read_text())
    used = state["prior_gpu_h"] + 8 * (time.time() - state["allocation_epoch"]) / 3600
    if used >= 60:
        raise RuntimeError(f"本轮实际分配已达 60 GPU·h：{used:.4f}")
    return used


def child(command, log, **environment):
    budget()
    with log.open("w") as output:
        process = subprocess.Popen(
            command,
            env={**ENV, **environment},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=CODE,
        )
        try:
            while process.poll() is None:
                time.sleep(5)
                budget()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"子进程失败，见 {log}")


def main(seed_only=False):
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Wrong pool")
    marker = ROOT / ("seed-complete.json" if seed_only else "complete.json")
    if marker.exists():
        raise FileExistsError("D3 已完成，不得重复启动")
    if not Path("/root/data/d123/runtime-ready.json").is_file():
        raise ValueError("Runtime asset barrier missing")
    event(
        "START",
        budget_gpu_h=budget(),
        code_snapshot=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip(),
    )
    runs = []
    completed = {
        json.loads(line).get("run")
        for line in (ROOT / "events.jsonl").read_text().splitlines()
        if json.loads(line).get("kind") == "DECODE_AND_M2_COMPLETE"
    }
    # 同环境重解 seed，避免将历史 runtime 的差异归因于人数 prompt。
    stages = (("seed", None),) if seed_only else (("true", 0), ("plus", 1), ("minus", -1))
    for arm, offset in stages:
        for repeat in (1, 2):
            run = f"d3-count-{arm}-w600-m2vllm-r{repeat}-20261222"
            runs.append(run)
            if run not in completed:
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
                        *(
                            [
                                "--speaker-counts",
                                str(ROOT / "counts/{ds}/counts.json"),
                                "--speaker-count-offset",
                                str(offset),
                            ]
                            if offset is not None
                            else []
                        ),
                    ],
                    ROOT / f"{run}.log",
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
                for row in raw:
                    for window in row["windows"]:
                        if offset is not None and window["prompt_speakers"] != window["reference_speakers"] + offset:
                            raise ValueError("Actual prompt count mismatch")
                pattern = f"/root/data/mwin/results/{run}/{dataset}/w*/details.raw.jsonl"
                if run in completed:
                    if not (Path("/root/data/lrl/link-m2") / run / dataset / "speaker_map.thr0.4.json").is_file():
                        raise ValueError("Completed decode has no M2 map")
                    continue
                child(
                    [
                        sys.executable,
                        "-m",
                        "vibevoice_asr.moss.speaker_link",
                        pattern,
                        f"/root/data/lrl/link-m2/{run}/{dataset}",
                        "--campplus",
                        "/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt",
                        "--thresholds",
                        "0.4",
                    ],
                    ROOT / f"{run}-{dataset}-link.log",
                    CUDA_VISIBLE_DEVICES="0",
                )
            event("DECODE_AND_M2_COMPLETE", run=run, budget_gpu_h=budget())
        pair = runs[-2:]
        child(
            [
                "nice",
                "-n",
                "19",
                "/root/data/wvote/score/venv/bin/python",
                "/root/data/wvote/score/score_m2.py",
                ",".join(pair),
                "ami-dev,alimeeting-eval",
                "--workers",
                "2",
                "--out",
                str(ROOT / "score"),
            ],
            ROOT / f"{arm}-score.log",
            CUDA_VISIBLE_DEVICES="",
        )
        event("ARM_COMPLETE", arm=arm, budget_gpu_h=budget())
        subprocess.run(["bbb", "sync", "--quiet", "--concurrency", "2", str(ROOT) + "/", BLOB], check=True)
    marker.write_text(json.dumps({"runs": runs, "budget_gpu_h": budget()}, indent=2) + "\n")
    subprocess.run(["bbb", "sync", "--quiet", "--concurrency", "2", str(ROOT) + "/", BLOB], check=True)
    event("COMPLETE", budget_gpu_h=budget())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-only", action="store_true")
    main(parser.parse_args().seed_only)
