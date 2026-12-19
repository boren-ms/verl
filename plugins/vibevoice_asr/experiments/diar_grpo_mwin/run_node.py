"""Pod runner for P3-E0: duration-balanced shards, one vLLM ``moss.window_decode`` process per GPU.

usage: python run_node.py RUN_ID MODE(m1|m3|m3b|m3b-silence|m3b-foreign) DATASET[,DATASET...] [extra window_decode args]
"{ds}" in an extra argument is replaced by the dataset name (P3-E0d: --prefix-plan .../{ds}.json).
MOSS_MODEL=<dir> (P3v3): decode this HF model instead of the base checkpoint.
SHARD_SEED=<int> (P3-E0d reruns): shuffle the sessions with this seed before the greedy
duration balancing (instead of longest first) and shuffle each shard's order, so shard
membership and vLLM batch composition differ from the unseeded run.
Manifests: /root/data/bmc/manifests/<dataset>.jsonl (same as base-model-compare).
Results: /root/data/mwin/results/<RUN_ID>/<dataset>/w<k>/, synced to Blob after each worker-dataset.
Requires the plugin installed for the vLLM entry point: pip install --no-deps -e plugins/vibevoice_asr.
"""

import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

RUN_ID, MODE, DATASETS = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
EXTRA = sys.argv[4:]
BMC = Path("/root/data/bmc")
OUT = Path("/root/data/mwin/results") / RUN_ID
BLOB = f"az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/results/{RUN_ID}/"
GPUS = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8)))).split(",")
SHARD_SEED = os.environ.get("SHARD_SEED")
MODEL = os.environ.get("MOSS_MODEL", str(BMC / "models/moss-10304d92"))  # P3v3: trained checkpoints
OUT.mkdir(parents=True, exist_ok=True)
status, lock = {}, threading.Lock()
ENV = {
    **os.environ,
    "VLLM_PLUGINS": "moss_td",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "MOSS_TD_MAX_AUDIO_S": os.environ.get("MOSS_TD_MAX_AUDIO_S", "200"),  # 600 s windows need >= 900
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONPATH": f"{BMC}/MOSS-Transcribe-Diarize:/root/code/verl/plugins/vibevoice_asr/src",
}


def shards(ds):
    rows = [json.loads(ln) for ln in (BMC / "manifests" / f"{ds}.jsonl").read_text().splitlines() if ln.strip()]
    load = {w: 0.0 for w in range(len(GPUS))}
    out = {w: [] for w in load}
    if SHARD_SEED is None:
        order = sorted(rows, key=lambda r: -r["duration"])
    else:
        order = list(rows)
        random.Random(f"{SHARD_SEED}|{ds}").shuffle(order)
    for r in order:
        w = min(load, key=load.get)
        out[w].append(r)
        load[w] += r["duration"]
    if SHARD_SEED is not None:
        for w in out:
            random.Random(f"{SHARD_SEED}|{ds}|{w}").shuffle(out[w])
    return out


plans = {ds: shards(ds) for ds in DATASETS}


def worker(w):
    for ds in DATASETS:
        rows = plans[ds][w]
        if not rows:
            continue
        wd = OUT / ds / f"w{w}"
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        args = [
            sys.executable,
            "-m",
            "vibevoice_asr.moss.window_decode",
            "--model",
            MODEL,
            "--manifest",
            str(wd / "manifest.jsonl"),
            "--output-dir",
            str(wd),
            "--mode",
            MODE,
            *[x.replace("{ds}", ds) for x in EXTRA],
        ]
        t = time.time()
        with open(wd / "decode.log", "a") as log:
            rc = subprocess.run(
                args, env={**ENV, "CUDA_VISIBLE_DEVICES": GPUS[w]}, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        with lock:
            status[f"{ds}/w{w}"] = {
                "gpu": GPUS[w],
                "returncode": rc,
                "elapsed_s": round(time.time() - t, 1),
                "sessions": len(rows),
            }
            (OUT / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True))
        print("DONE", ds, w, rc, round(time.time() - t, 1), flush=True)
        subprocess.run(
            ["bbb", "sync", f"{OUT}/", BLOB], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


print(
    "CONFIG",
    json.dumps(
        {
            "run": RUN_ID,
            "mode": MODE,
            "datasets": DATASETS,
            "extra": EXTRA,
            "shard_seed": SHARD_SEED,
            "model": MODEL,
            "shards": {ds: {w: [r["id"] for r in rows] for w, rows in plan.items()} for ds, plan in plans.items()},
            "git": subprocess.run(
                ["git", "-C", "/root/code/verl", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
        }
    ),
    flush=True,
)
threads = [threading.Thread(target=worker, args=(w,)) for w in range(len(GPUS))]
for t in threads:
    t.start()
for t in threads:
    t.join()
subprocess.run(["bbb", "sync", f"{OUT}/", BLOB], check=False, stdout=subprocess.DEVNULL)
bad = [k for k, v in status.items() if v["returncode"] != 0]
print("FINISHED", json.dumps(status, sort_keys=True), "FAILED", bad, flush=True)
if bad:
    raise SystemExit(f"failed: {bad}")
