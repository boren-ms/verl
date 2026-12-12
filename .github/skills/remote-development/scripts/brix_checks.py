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

"""Bounded Brix commands shared by the submission preflight and job waiter."""

import json
import os
import re
import shlex
import signal
import subprocess

RAY = 'if command -v ray >/dev/null 2>&1; then ray "$@"; else python -m ray.scripts.scripts "$@"; fi'
JOB_LIST = """import json
from ray.job_submission import JobSubmissionClient
jobs = JobSubmissionClient('http://127.0.0.1:8265').list_jobs()
print(json.dumps([{'submission_id': j.submission_id, 'status': j.status} for j in jobs]))
"""


def resource_name(value):
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", value):
        raise ValueError("Expected one explicit Kubernetes name; patterns are forbidden")
    return value


def run(command, timeout=90):
    # Kill the whole local picker/ssh process group on timeout, so descendants
    # cannot retain the captured pipes and keep communicate() waiting forever.
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            return subprocess.CompletedProcess(command, 124, "", "Command timed out")


def output(result):
    return result.stdout + "\n" + result.stderr


class Brix:
    def __init__(self, cluster, namespace):
        self.cluster = cluster
        self.namespace = namespace

    def command(self, action, *args):
        return run(["picker", "brix", action, "-c", self.cluster, "-n", self.namespace, *args])

    def ssh(self, target, command):
        return self.command("ssh", "--wait=false", resource_name(target), "--", "bash -lc " + shlex.quote(command))

    def ray(self, target, *args):
        return self.ssh(target, "bash -c " + shlex.quote(RAY) + " ray " + shlex.join(args))

    def jobs(self, pool):
        # Ray's list CLI prints Python repr, not JSON, and has no --format flag.
        # Run the required CLI check, then query the same head dashboard with the SDK.
        command = "bash -c " + shlex.quote(RAY) + " ray job list >&2"
        return self.ssh(pool, command + " && python -c " + shlex.quote(JOB_LIST))

    def pool_state(self, pool):
        result = self.command("pools", "-a", "--match-fields", "name", resource_name(pool))
        if result.returncode:
            raise RuntimeError("Cannot query pool control plane")
        # Use the documented table's exact name cell; never infer Paused from SSH failure.
        rows = [line.split() for line in result.stdout.splitlines() if pool in line.split()]
        if not rows:
            # An empty successful listing is how Brix reports no matching pools.
            if not result.stdout.strip() or "NAME" in result.stdout.upper() or "no pools" in output(result).lower():
                return "MISSING"
            raise RuntimeError("Unrecognized pool listing")
        if len(rows) != 1:
            raise RuntimeError("Ambiguous pool listing")
        row = rows[0].copy()
        row.remove(pool)
        cells = {cell.upper() for cell in row}
        states = cells & {"PAUSED", "READY", "RUNNING", "PENDING", "ASSIGNING", "FAILED"}
        if len(states) == 1:
            return states.pop()
        raise RuntimeError("Unrecognized pool state")

    def pods(self, pool):
        result = run(["kubectl", "--context", self.cluster, "-n", self.namespace, "get", "pods", "-o", "json"])
        if result.returncode:
            raise RuntimeError("Cannot enumerate pool pods")
        pods = []
        for pod in json.loads(result.stdout)["items"]:
            metadata = pod["metadata"]
            owners = metadata.get("ownerReferences", [])
            if not any(o.get("kind") == "Pool" and o.get("name") == pool for o in owners):
                continue
            ready = any(
                c.get("type") == "Ready" and c.get("status") == "True" for c in pod["status"].get("conditions", [])
            )
            if metadata.get("deletionTimestamp") or not ready:
                raise RuntimeError("Pool has a terminating or unready pod")
            pods.append(resource_name(metadata["name"]))
        if not pods:
            raise RuntimeError("No Ready pods owned by the exact Pool; cannot verify all GPUs")
        return sorted(pods)
