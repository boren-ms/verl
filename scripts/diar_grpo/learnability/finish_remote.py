"""Remote CPU queue for completed inference shards; at most two scorers."""

import concurrent.futures
import os
import subprocess
import time
from pathlib import Path

root = Path("/root/data/preflight")
python = "/root/data/wvote/score/venv/bin/python"
env = {
    **os.environ,
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONPATH": "/root/code/verl/plugins/phimm/src:/root/code/verl/plugins/vibevoice_asr/src:/root/code/verl",
}


def score(shard):
    with (root / f"score-{shard}.log").open("w") as log:
        subprocess.run(
            [python, str(root / "score.py"), "--out", str(root / "out"), "--shard", str(shard)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return shard


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    submitted = {}
    while len(submitted) < 8:
        for shard in range(8):
            if shard not in submitted and (root / "out" / f"sample-{shard}.done").exists():
                submitted[shard] = executor.submit(score, shard)
        for future in submitted.values():
            if future.done():
                future.result()
        time.sleep(10)
    for future in concurrent.futures.as_completed(submitted.values()):
        print("SCORED", future.result(), flush=True)
with (root / "aggregate.log").open("w") as log:
    subprocess.run(
        [python, str(root / "aggregate.py"), "--out", str(root / "out")],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )
(root / "all.done").write_text(str(time.time()))
print("ALL_DONE", flush=True)
