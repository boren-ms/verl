#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check every pool pod, source snapshot, Ray capacity and W&B before submission."""

import argparse
import json
import re
import shlex
import sys

from brix_checks import Brix, resource_name

REPO = "/root/code/verl"
INSTALL = "uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio"
# Output only booleans for secrets. Resolve symlinks before checking the source root.
PROBE = """import json, os, pathlib, subprocess
try:
    import verl
    source = str(pathlib.Path(verl.__file__).resolve())
except ImportError:
    source = ''
print(json.dumps({'source': source,
    'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'wandb': {k: bool(os.environ.get(k)) for k in
              ['WANDB_API_KEY', 'WANDB_BASE_URL', 'WANDB_ENTITY']}}))
"""


def probe(brix, pod):
    result = brix.ssh(pod, f"cd {REPO} && python -c {shlex.quote(PROBE)}")
    if result.returncode:
        raise RuntimeError(f"Environment probe failed on {pod}")
    return json.loads(result.stdout)


def check(args, brix):
    pods = brix.pods(args.pool)
    if len(pods) < args.nnodes:
        raise RuntimeError("Not enough Ready pool pods")
    for pod in pods:
        info = probe(brix, pod)
        if info["head"] != args.snapshot:
            raise RuntimeError(f"Snapshot mismatch on {pod}")
        if not info["source"].startswith(REPO + "/"):
            if not args.fix:
                raise RuntimeError(f"Editable source outside {REPO} on {pod}; use --fix")
            result = brix.ssh(pod, f"cd {REPO} && {INSTALL}")
            if result.returncode:
                raise RuntimeError(f"Editable installation failed on {pod}")
            info = probe(brix, pod)
            if not info["source"].startswith(REPO + "/") or info["head"] != args.snapshot:
                raise RuntimeError(f"Editable repair verification failed on {pod}")
        if args.logger == "wandb" and not all(info["wandb"].values()):
            raise RuntimeError(f"W&B variables missing on {pod}; configure Secret or use --logger console")
        print(
            json.dumps({"pod": pod, "source": info["source"], "snapshot": info["head"], "wandb_present": info["wandb"]})
        )
    ray = brix.ray(args.pool, "status")
    if ray.returncode:
        raise RuntimeError("ray status failed")
    # Typical Resources section: '0.0/16.0 GPU'. Do not sum per-node or demand lines.
    totals = re.findall(r"^\s*[\d.]+\s*/\s*([\d.]+)\s+GPU\s*$", ray.stdout + "\n" + ray.stderr, re.MULTILINE)
    if len(totals) != 1 or float(totals[0]) < args.nnodes * args.gpus:
        raise RuntimeError("Ray GPU total missing, ambiguous or below requested nnodes*gpus")
    if brix.pods(args.pool) != pods:
        raise RuntimeError("Pool membership changed during preflight")
    print(json.dumps({"preflight": "PASSED", "gpu_total": float(totals[0]), "pods": pods}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=resource_name)
    parser.add_argument(
        "--snapshot", required=True, help="Full snapshot SHA reported by bpush, not necessarily local HEAD"
    )
    parser.add_argument("--nnodes", type=int, required=True)
    parser.add_argument("--gpus", type=int, default=8, help="GPUs per node")
    parser.add_argument("--logger", choices=("wandb", "console"), default="wandb")
    parser.add_argument(
        "--fix", action="store_true", help="Repair editable installs only; never change source revision"
    )
    parser.add_argument("--cluster", default="prod-westus2-cw-6", type=resource_name)
    parser.add_argument("--namespace", default="boren", type=resource_name)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.snapshot) or args.nnodes < 1 or args.gpus < 1:
        parser.error("Require a full 40-character snapshot SHA and positive GPU topology")
    try:
        return check(args, Brix(args.cluster, args.namespace))
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"preflight": "FAILED", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
