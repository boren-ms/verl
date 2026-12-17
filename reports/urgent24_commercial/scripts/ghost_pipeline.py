import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

import blobfile as bf

parser = argparse.ArgumentParser()
parser.add_argument("--zero-attempt", type=int, default=1)
args = parser.parse_args()
root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
cpu_pool = "remax-b2-2nd33-lf-n1-critical"
gpu_pool = "seed-s3v2-enus-n1-critical"
cpu_environment = (
    "cd /tmp/urgent24_commercial/checkout && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
    "MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "
    "PYTHONPATH=/tmp/urgent24_commercial/checkout/plugins/phimm/src:/tmp/urgent24_commercial/checkout && "
)
cpu_python = "nice -n 19 ionice -c 3 /tmp/urgent24_commercial/.venv/bin/python -u "


def remote(pool, command, asynchronous=False):
    arguments = [
        "picker",
        "brix",
        "ssh",
        "-c",
        "prod-westus2-cw-6",
        "-n",
        "boren",
        pool,
        "--",
        "bash -l -c " + shlex.quote(command),
    ]
    if asynchronous:
        return subprocess.Popen(arguments)
    subprocess.run(arguments, check=True)


def fetch_script(name):
    return "python -c " + shlex.quote(
        "import blobfile as bf; bf.copy("
        + repr(prefix + "scripts/" + name + ".py")
        + ","
        + repr("/tmp/urgent24_commercial/" + name + ".py")
        + ",overwrite=True)"
    )


deadline = time.monotonic() + 1200
while not bf.exists(prefix + "results/seed2_full.jsonl"):
    if time.monotonic() > deadline:
        raise TimeoutError("等待方案A三版超时，检查GPU与预算。")
    time.sleep(20)
for name in ["ghost_zero", "ghost_minus3"]:
    if not bf.exists(prefix + "renders/" + name + ".package.json"):
        raise RuntimeError("方案B dev渲染尚未完成：" + name)
preregister_copy = "python -c " + shlex.quote(
    "import blobfile as bf; bf.copy("
    + repr(prefix + "ghost_preregister.json")
    + ',"/tmp/urgent24_commercial/ghost_preregister.json",overwrite=True)'
)
remote(
    gpu_pool,
    "cd /root/code/verl && "
    + preregister_copy
    + " && "
    + fetch_script("ghost_calibrate")
    + " && "
    + fetch_script("decode")
    + " && python -u /tmp/urgent24_commercial/decode.py --name ghost_zero --dev --attempt "
    + str(args.zero_attempt)
    + " && python -u /tmp/urgent24_commercial/decode.py --name ghost_minus3 --dev"
    + " && python -u /tmp/urgent24_commercial/ghost_calibrate.py --propose",
)
bf.copy(prefix + "ghost_proposal.json", str(root / "ghost_proposal.json"), overwrite=True)
proposal = json.loads((root / "ghost_proposal.json").read_text())
offset = proposal["offset_db"]
remote(
    cpu_pool,
    cpu_environment
    + cpu_python
    + "/tmp/urgent24_commercial/render.py --name ghost_interpolated --seed 0 --offset "
    + str(offset)
    + " --noise-root noise_ghost --scheme B",
)
remote(
    gpu_pool,
    "cd /root/code/verl && python -u /tmp/urgent24_commercial/decode.py --name ghost_interpolated --dev "
    "&& python -u /tmp/urgent24_commercial/ghost_calibrate.py",
)
bf.copy(prefix + "freeze_ghost.json", str(root / "freeze_ghost.json"), overwrite=True)
frozen = json.loads((root / "freeze_ghost.json").read_text())
selected = frozen["selected"]["name"]
offset = frozen["selected"]["offset_db"]
gpu_job = remote(
    gpu_pool,
    "cd /root/code/verl && python -u /tmp/urgent24_commercial/decode.py --name "
    + selected
    + " --freeze-name freeze_ghost.json",
    asynchronous=True,
)
cpu_commands = [
    cpu_environment + fetch_script("ghost_audit") + " && " + cpu_python + "/tmp/urgent24_commercial/ghost_audit.py"
]
for name, seed, noise in [
    ("ghost_seed1", 1, "noise_ghost"),
    ("ghost_seed2", 2, "noise_ghost"),
    ("ghost_noesc", 0, "noise_ghost_noesc"),
]:
    cpu_commands.append(
        cpu_python
        + "/tmp/urgent24_commercial/render.py --name "
        + name
        + " --seed "
        + str(seed)
        + " --offset "
        + str(offset)
        + " --noise-root "
        + noise
        + " --scheme B"
    )
remote(cpu_pool, " && ".join(cpu_commands))
if gpu_job.wait():
    raise RuntimeError("方案B seed0全量解码失败。")
remote(
    gpu_pool,
    "cd /root/code/verl && "
    + " && ".join(
        "python -u /tmp/urgent24_commercial/decode.py --name " + name + " --freeze-name freeze_ghost.json"
        for name in ["ghost_seed1", "ghost_seed2", "ghost_noesc"]
    ),
)
print(
    json.dumps({"complete": True, "scheme": "B", "selected": selected, "offset_db": offset, "additional_noesc": True}),
    flush=True,
)
