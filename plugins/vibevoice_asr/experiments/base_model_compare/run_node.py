"""Pod runner: duration-balanced shards over GPUs x procs, one moss.decode process per worker.

usage: python run_node.py RUN_ID WINDOW_SECONDS PROCS_PER_GPU DATASET[,DATASET...] [extra decode args]
Manifests: /root/data/bmc/manifests/<dataset>.jsonl. Results: /root/data/bmc/results/<RUN_ID>/<dataset>/w<k>/
synced to Blob after each worker-dataset.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

RUN_ID, WINDOW, PROCS, DATASETS = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
EXTRA = sys.argv[5:]
D = Path("/root/data/bmc")
OUT = D / "results" / RUN_ID
BLOB = f"az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/base-model-compare/results/{RUN_ID}/"
GPUS = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8)))).split(",")
WORKERS = [(g, k) for g in range(len(GPUS)) for k in range(PROCS)]
OUT.mkdir(parents=True, exist_ok=True)
status, lock = {}, threading.Lock()


def shards(ds):
    rows = [json.loads(l) for l in (D / "manifests" / f"{ds}.jsonl").read_text().splitlines() if l.strip()]
    load = {w: 0.0 for w in range(len(WORKERS))}
    out = {w: [] for w in load}
    for r in sorted(rows, key=lambda r: -r["duration"]):
        w = min(load, key=load.get)
        out[w].append(r)
        load[w] += r["duration"]
    return out


plans = {ds: shards(ds) for ds in DATASETS}


def worker(w):
    gpu, _ = WORKERS[w]
    for ds in DATASETS:
        rows = plans[ds][w]
        if not rows:
            continue
        wd = OUT / ds / f"w{w}"
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        args = [sys.executable, "-m", "vibevoice_asr.moss.decode", "--model", str(D / "models/moss-10304d92"),
                "--manifest", str(wd / "manifest.jsonl"), "--output-dir", str(wd), "--window-seconds", WINDOW, *EXTRA]
        t = time.time()
        with open(wd / "decode.log", "a") as log:
            rc = subprocess.run(args, env={**os.environ, "CUDA_VISIBLE_DEVICES": GPUS[gpu]}, stdout=log, stderr=subprocess.STDOUT).returncode
        with lock:
            status[f"{ds}/w{w}"] = {"gpu": gpu, "returncode": rc, "elapsed_s": round(time.time() - t, 1), "sessions": len(rows)}
            (OUT / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True))
        print("DONE", ds, w, rc, round(time.time() - t, 1), flush=True)
        subprocess.run(["bbb", "sync", f"{OUT}/", BLOB], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


print("CONFIG", json.dumps({"run": RUN_ID, "window": WINDOW, "procs": PROCS, "datasets": DATASETS, "extra": EXTRA}), flush=True)
threads = [threading.Thread(target=worker, args=(w,)) for w in range(len(WORKERS))]
for t in threads:
    t.start()
for t in threads:
    t.join()
subprocess.run(["bbb", "sync", f"{OUT}/", BLOB], check=False, stdout=subprocess.DEVNULL)
bad = [k for k, v in status.items() if v["returncode"] != 0]
print("FINISHED", json.dumps(status, sort_keys=True), "FAILED", bad, flush=True)
if bad:
    raise SystemExit(f"failed: {bad}")
