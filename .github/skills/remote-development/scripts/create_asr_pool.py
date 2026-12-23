#!/usr/bin/env python3
# Copyright 2026 Bo Ren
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
"""Write or apply a native Picker workload for a single-node ASR Ray service."""

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path


def workload(args):
    ray_command = [
        "python",
        "-m",
        "ray.scripts.scripts",
        "start",
        "--head",
        "--port=6379",
        "--dashboard-host=0.0.0.0",
        "--dashboard-port=8265",
        f"--num-gpus={args.gpus}",
        f"--object-store-memory={args.object_store_gib * 1024**3}",
        "--block",
    ]
    return {
        "name": args.name,
        "namespace": args.namespace,
        "cluster": args.cluster,
        "git": {"spec": {"project_root": "/root/code"}},
        "pool": {
            "spec": {
                "required_pods": 1,
                "size": {"resource": "PRIMARY_RESOURCE_GPU", "quantity": str(args.gpus)},
                "image": args.image,
                "quota": args.quota,
                "priority": args.priority,
                "git": args.name,
                "annotations": {
                    "brix.openai.com/azure": "enabled",
                    "brix.openai.com/azure-login": "disabled",
                    "brix.openai.com/ca": "enabled",
                    "brix.openai.com/git": "enabled",
                    "brix.openai.com/git-alternates": "enabled",
                },
                "entrypoint": ["/bin/bash", "-lc", "set -e\nexec " + shlex.join(ray_command)],
                "ports": {"ray": 6379, "dashboard": 8265},
                "volumes": [{"name": "shared-memory", "mount_path": "/dev/shm", "memory": {}}],
                "envs": [
                    {"name": "RCALL_KUBE_CLUSTER", "value": args.cluster},
                    {"name": "RCALL_BACKEND", "value": "brix"},
                    {"name": "RCALL_JOB_NAME", "value": args.name},
                ],
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--image", required=True, help="Verified image@sha256:digest")
    parser.add_argument("--cluster", default="prod-westus2-cw-6")
    parser.add_argument("--namespace", default="boren")
    parser.add_argument("--quota", default="team-moonfire-speech")
    parser.add_argument("--priority", default="PRIORITY_CRITICAL")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--object-store-gib", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Create the workload; otherwise only write JSON")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", args.name):
        parser.error("--name must be a Kubernetes resource name of at most 63 characters")
    if not re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", args.image):
        parser.error("--image must specify an immutable sha256 digest")
    if args.gpus < 1 or args.object_store_gib < 1:
        parser.error("GPU count and object-store size must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(workload(args), indent=2) + "\n")
    print(f"Wrote {args.output}")
    if args.apply:
        # This is creation, not a formatting/dry-run operation. Check all pool states first.
        pools = json.loads(
            subprocess.check_output(
                [
                    "picker",
                    "brix",
                    "pool",
                    "list",
                    "-a",
                    "--include-queued",
                    "-c",
                    args.cluster,
                    "-n",
                    args.namespace,
                    "-o",
                    "json",
                    args.name,
                ],
                text=True,
            )
        )
        if pools:
            parser.error(f"pool {args.name} already exists; choose an unused name")
        checkout = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
        common = subprocess.check_output(
            [
                "git",
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            text=True,
        ).strip()
        repository = Path(common).parent.name
        subprocess.run(
            [
                "picker",
                "brix",
                "create",
                "--from",
                str(args.output.resolve()),
                "--repositories",
                repository,
                "--path",
                f"{repository}={checkout}",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
