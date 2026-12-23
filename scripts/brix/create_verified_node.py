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
"""Render or create a fresh one-node Brix pool using the verified image recipe."""

import argparse
import copy
import json
import pickle
import runpy
import subprocess
import tempfile
import uuid
import zlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", default="enhc-1k-rs23-hard-n2-critical")
    parser.add_argument("--cluster", default="prod-westus2-cw-6")
    parser.add_argument("--namespace", default="boren")
    parser.add_argument("--openai-commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    kube = ["kubectl", "--context", args.cluster, "-n", args.namespace]

    def get(kind, name):
        return json.loads(subprocess.check_output(kube + ["get", kind, name, "-o", "json"]))

    # Fail before any writes if the destination already exists.
    exists = subprocess.run(
        kube + ["get", "pool", args.name, "--ignore-not-found", "-o", "name"],
        capture_output=True,
        text=True,
        check=True,
    )
    if exists.stdout.strip():
        raise ValueError(f"Pool {args.name} already exists")
    source = get("pool", args.source)
    git = get("git", args.source)
    recipe = runpy.run_path(str(Path(__file__).with_name("verified_remax.rcall.py")))
    source_pod = get("pod", args.source + "-0")
    main_status = next(c for c in source_pod["status"]["containerStatuses"] if c["name"] == "main")
    if not main_status["ready"] or main_status["imageID"] != recipe["DOCKER_IMAGE"]:
        raise ValueError("Source pod must be Ready and running the verified image digest")

    spec = copy.deepcopy(source["spec"])
    for key in ("allocation", "schedulingUpdatedAt", "session"):
        spec.pop(key, None)
    spec["suspend"] = False
    spec["workers"].update(replicas=1, spareReplicas=0, podsMultiple=1)
    template = spec["workers"]["template"]
    for metadata in (source["metadata"], template["metadata"]):
        for key in ("job_id", "session_id"):
            metadata.get("labels", {}).pop(key, None)
        for key in (
            "kubectl.kubernetes.io/last-applied-configuration",
            "brix.openai.com/created-by",
            "rayfract.openai.com/ray_done",
            "rcall_call_timestamp",
        ):
            metadata.get("annotations", {}).pop(key, None)
    container = next(c for c in template["spec"]["containers"] if c["name"] == "main")
    container["image"] = recipe["DOCKER_IMAGE"]
    container["env"] = [e for e in container.get("env", []) if e["name"] != "BRIX_JOB_ID"]
    pool = {
        "apiVersion": source["apiVersion"],
        "kind": "Pool",
        "metadata": {
            "name": args.name,
            "namespace": args.namespace,
            "labels": source["metadata"].get("labels", {}),
            "annotations": source["metadata"].get("annotations", {}),
        },
        "spec": spec,
    }
    pool = json.loads(json.dumps(pool).replace(args.source, args.name))
    git_spec = copy.deepcopy(git["spec"])
    for repo, config in git_spec["repositories"].items():
        config["remote"] = (
            f"https://brix-git-{args.namespace}-brix.int.prod-westus3-26.dev.openai.org/api/v1/extensions/git/{repo}"
        )
        config["generation"] = str(uuid.uuid4())
    if args.openai_commit:
        git_spec["repositories"]["openai"].update(commit=args.openai_commit, ref="commit-" + args.openai_commit)
    git_object = {
        "apiVersion": git["apiVersion"],
        "kind": "Git",
        "metadata": {"name": args.name, "namespace": args.namespace},
        "spec": git_spec,
    }
    startup = {
        "USE_MPI": False,
        "MPI_PROC_PER_MACHINE": 1,
        "USER_ENVIRONMENT": {"CACHE_SVC_NAMESPACE": "orange"},
        "EXTRA_SETUP": recipe["EXTRA_SETUP"],
    }
    # Reuse the source Ray entrypoint; it derives the node count from the new Pool.
    with tempfile.TemporaryDirectory() as tmp:
        entrypoint = Path(tmp) / "entrypoint.zpickle"
        storage = source["spec"]["workers"]["template"]["metadata"]["annotations"]["brix.openai.com/storage"]
        subprocess.run(
            ["bbb", "cp", storage + "/share/rcall/entrypoint.zpickle", str(entrypoint)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        files = {
            "startup-config.zpickle": zlib.compress(pickle.dumps(startup)),
            "entrypoint.zpickle": entrypoint.read_bytes(),
        }
    manifest = {"apiVersion": "v1", "kind": "List", "items": [git_object, pool]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    startup_dir = args.output.parent / (args.name + "-startup")
    startup_dir.mkdir(exist_ok=True)
    for filename, content in files.items():
        (startup_dir / filename).write_bytes(content)
    if args.apply:
        storage = pool["spec"]["workers"]["template"]["metadata"]["annotations"]["brix.openai.com/storage"]
        subprocess.run(["bbb", "sync", str(startup_dir) + "/", storage + "/share/rcall/"], check=True)
        subprocess.run(kube + ["create", "-f", str(args.output)], check=True)
    print(args.output)


if __name__ == "__main__":
    main()
