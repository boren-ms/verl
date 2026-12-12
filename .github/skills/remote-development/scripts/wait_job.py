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

"""Wait for a Ray submission; optionally pause its explicitly named, idle pool."""

import argparse
import json
import re
import sys
import time

from brix_checks import Brix, output, resource_name

TERMINAL = {"SUCCEEDED": 0, "FAILED": 1, "STOPPED": 1}
STATUSES = (*TERMINAL, "RUNNING", "PENDING")


def job_status(result):
    text = re.sub(r"\x1b\[[0-9;]*m", "", output(result))
    # Ray CLI writes status and terminal messages to stderr in some versions.
    patterns = [
        r"\bstatus(?: for job [^\n]+?)?[:\s]+(SUCCEEDED|FAILED|STOPPED|RUNNING|PENDING)\b",
        r"\bJob\s+.+?\s+(?:was\s+)?(succeeded|failed|stopped)\b",
    ]
    states = {m.upper() for pattern in patterns for m in re.findall(pattern, text, re.IGNORECASE)}
    return states.pop() if len(states) == 1 else None


def pause_idle(brix, pool, verify_attempts, interval):
    state = brix.pool_state(pool)
    if state == "PAUSED":
        return "PAUSED"
    if state not in {"READY", "RUNNING"}:
        raise RuntimeError(f"Pool state is {state}; refusing pause")
    pods = brix.pods(pool)
    jobs = brix.jobs(pool)
    if jobs.returncode:
        raise RuntimeError("Cannot list Ray jobs; refusing pause")
    # CLI log messages may be on stderr. Only stdout may contain the JSON document.
    records = json.loads(jobs.stdout)
    if not isinstance(records, list):
        raise RuntimeError("Unexpected Ray job list")
    for job in records:
        if not isinstance(job, dict) or job.get("status") not in STATUSES:
            raise RuntimeError("Unknown Ray job state; refusing pause")
        if job["status"] in {"RUNNING", "PENDING"}:
            raise RuntimeError(f"Active Ray job {job.get('submission_id', 'unknown')}; refusing pause")
    for pod in pods:
        gpu = brix.ssh(pod, "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits")
        if gpu.returncode or gpu.stdout.strip():
            raise RuntimeError(f"GPU processes present or query failed on {pod}; refusing pause")
    if brix.pods(pool) != pods:
        raise RuntimeError("Pool membership changed; refusing pause")
    result = brix.command("pause", "--match-fields", "name", pool)
    if result.returncode:
        raise RuntimeError("Brix pause failed")
    for attempt in range(verify_attempts):
        if brix.pool_state(pool) == "PAUSED":
            return "PAUSED"
        if attempt + 1 < verify_attempts:
            time.sleep(interval)
    raise RuntimeError("Pause not confirmed by control plane")


def wait(args, brix):
    failures = 0
    while True:
        result = brix.ray(args.pool, "job", "status", args.submission_id)
        state = job_status(result) if result.returncode in (0, 1) else None
        if state is None:
            failures += 1
            if failures >= args.max_failures:
                pool_state = brix.pool_state(args.pool)
                raise RuntimeError(f"{failures} consecutive SSH/status failures; pool={pool_state}")
        else:
            failures = 0
            print(json.dumps({"submission_id": args.submission_id, "status": state}), flush=True)
            if state in TERMINAL:
                code = TERMINAL[state]
                pause = "NOT_REQUESTED"
                if args.then_pause:
                    try:
                        pause = pause_idle(brix, args.then_pause, args.pause_checks, args.interval)
                    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                        pause = str(exc)
                        code = 3
                print(
                    json.dumps({"status": state, "job_exit_code": TERMINAL[state], "exit_code": code, "pause": pause}),
                    flush=True,
                )
                return code
        time.sleep(args.interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=resource_name)
    parser.add_argument("--submission-id", required=True)
    parser.add_argument(
        "--then-pause", type=resource_name, help="Exact pool named in the worker spec; must equal --pool"
    )
    parser.add_argument("--cluster", default="prod-westus2-cw-6", type=resource_name)
    parser.add_argument("--namespace", default="boren", type=resource_name)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--max-failures", type=int, default=3)
    parser.add_argument("--pause-checks", type=int, default=10)
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.max_failures < 1 or args.pause_checks < 1:
        parser.error("Intervals and retry limits must be positive")
    if args.then_pause and args.then_pause != args.pool:
        parser.error("--then-pause must equal --pool")
    try:
        return wait(args, Brix(args.cluster, args.namespace))
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"status": "UNKNOWN", "exit_code": 2, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
