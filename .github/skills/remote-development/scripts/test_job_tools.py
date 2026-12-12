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

"""CPU-only command mocks; never connect to Brix or initialize GPUs."""

import argparse
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

import brix_checks
import preflight
import wait_job


def result(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def args(**overrides):
    values = dict(
        pool="owned-pool",
        submission_id="run-1",
        then_pause=None,
        max_failures=2,
        interval=0.01,
        pause_checks=2,
        snapshot="a" * 40,
        nnodes=1,
        gpus=8,
        fix=False,
        logger="wandb",
    )
    return argparse.Namespace(**(values | overrides))


class WaitTests(unittest.TestCase):
    def test_stderr_status_and_terminal_messages(self):
        for state in wait_job.STATUSES:
            self.assertEqual(wait_job.job_status(result(stderr=f"Status for job 'run-1': {state}")), state)
        for state in wait_job.TERMINAL:
            self.assertEqual(wait_job.job_status(result(stderr=f"Job 'run-1' {state.lower()}")), state)
        self.assertEqual(wait_job.job_status(result(stderr="Job 'run-1' was stopped")), "STOPPED")

    def test_conflicting_or_unknown_output_is_not_success(self):
        self.assertIsNone(wait_job.job_status(result("status: RUNNING", "status: SUCCEEDED")))
        self.assertIsNone(wait_job.job_status(result(stderr="ray: command not found", code=127)))

    @patch("wait_job.time.sleep")
    def test_running_then_success(self, sleep):
        brix = Mock()
        brix.ray.side_effect = [result(stderr="status: RUNNING"), result(stderr="Job 'run-1' succeeded")]
        self.assertEqual(wait_job.wait(args(), brix), 0)
        sleep.assert_called_once()
        brix.command.assert_not_called()

    def test_failed_job_exit_code(self):
        brix = Mock()
        brix.ray.return_value = result(stderr="Job 'run-1' failed", code=1)
        self.assertEqual(wait_job.wait(args(), brix), 1)

    @patch("wait_job.time.sleep")
    def test_ssh_failure_queries_pool_and_stops(self, sleep):
        for state in ("PAUSED", "MISSING", "READY"):
            brix = Mock()
            brix.ray.return_value = result(stderr="connection refused", code=255)
            brix.pool_state.return_value = state
            with self.assertRaisesRegex(RuntimeError, state):
                wait_job.wait(args(), brix)
            self.assertEqual(brix.ray.call_count, 2)
            brix.pool_state.assert_called_once_with("owned-pool")

    def idle_brix(self):
        brix = Mock()
        brix.pool_state.side_effect = ["READY", "PAUSED"]
        brix.pods.return_value = ["owned-pool-0", "owned-pool-1"]
        brix.jobs.return_value = result(json.dumps([{"submission_id": "run-1", "status": "SUCCEEDED"}]))
        brix.ssh.return_value = result()
        brix.command.return_value = result()
        return brix

    def test_pause_checks_each_gpu_pod_and_confirms_control_plane(self):
        brix = self.idle_brix()
        self.assertEqual(wait_job.pause_idle(brix, "owned-pool", 2, 0), "PAUSED")
        self.assertEqual(brix.ssh.call_count, 2)
        brix.command.assert_called_once_with("pause", "--match-fields", "name", "owned-pool")

    def test_already_paused_is_idempotent(self):
        brix = Mock()
        brix.pool_state.return_value = "PAUSED"
        self.assertEqual(wait_job.pause_idle(brix, "owned-pool", 2, 0), "PAUSED")
        brix.command.assert_not_called()
        brix.ssh.assert_not_called()

    def test_missing_or_unready_pool_never_pauses(self):
        for state in ("MISSING", "ASSIGNING", "PENDING", "FAILED"):
            brix = Mock()
            brix.pool_state.return_value = state
            with self.assertRaisesRegex(RuntimeError, state):
                wait_job.pause_idle(brix, "owned-pool", 2, 0)
            brix.pods.assert_not_called()
            brix.command.assert_not_called()

    def test_other_active_job_blocks_pause(self):
        for state in ("RUNNING", "PENDING", "UNKNOWN"):
            brix = self.idle_brix()
            brix.jobs.return_value = result(json.dumps([{"submission_id": "other", "status": state}]))
            with self.assertRaises(RuntimeError):
                wait_job.pause_idle(brix, "owned-pool", 2, 0)
            brix.command.assert_not_called()

    def test_gpu_process_or_failed_query_blocks_pause(self):
        for gpu in (result("1234\n"), result(code=1)):
            brix = self.idle_brix()
            brix.ssh.return_value = gpu
            with self.assertRaises(RuntimeError):
                wait_job.pause_idle(brix, "owned-pool", 2, 0)
            brix.command.assert_not_called()

    def test_invalid_job_list_blocks_pause(self):
        for jobs in (result("not json"), result("{}"), result(code=1)):
            brix = self.idle_brix()
            brix.jobs.return_value = jobs
            with self.assertRaises((RuntimeError, ValueError)):
                wait_job.pause_idle(brix, "owned-pool", 2, 0)
            brix.command.assert_not_called()

    def test_changing_membership_blocks_pause(self):
        brix = self.idle_brix()
        brix.pods.side_effect = [["owned-pool-0"], ["owned-pool-0", "owned-pool-1"]]
        with self.assertRaisesRegex(RuntimeError, "membership"):
            wait_job.pause_idle(brix, "owned-pool", 2, 0)
        brix.command.assert_not_called()

    @patch("wait_job.time.sleep")
    def test_pause_must_be_verified(self, sleep):
        brix = self.idle_brix()
        brix.pool_state.side_effect = None
        brix.pool_state.return_value = "READY"
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            wait_job.pause_idle(brix, "owned-pool", 2, 0)

    def test_terminal_job_preserved_when_pause_blocked(self):
        brix = self.idle_brix()
        brix.ray.return_value = result("status: SUCCEEDED")
        brix.jobs.return_value = result('[{"status":"RUNNING"}]')
        self.assertEqual(wait_job.wait(args(then_pause="owned-pool"), brix), 3)
        brix.command.assert_not_called()

    def test_no_patterns_or_other_pause_targets(self):
        for name in ("*", "owned-*", "", "x,y", "-all", "a;echo"):
            with self.assertRaises(ValueError):
                brix_checks.resource_name(name)
        with self.assertRaises(SystemExit):
            wait_job.main(["--pool", "owned-pool", "--submission-id", "run-1", "--then-pause", "other"])


class CommandTests(unittest.TestCase):
    @patch("brix_checks.run")
    def test_login_shell_and_ray_module_fallback(self, run):
        brix_checks.Brix("cluster", "ns").ray("owned-pool", "job", "status", "id;echo unsafe")
        command = run.call_args.args[0]
        self.assertEqual(command[:3], ["picker", "brix", "ssh"])
        self.assertIn("--wait=false", command)
        self.assertIn("bash -lc", command[-1])
        self.assertIn("python -m ray.scripts.scripts", command[-1])

    def test_ray_not_on_path_executes_module(self):
        # Execute the actual fallback shell against a fake python, with no ray in PATH.
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            python.chmod(0o755)
            fallback = subprocess.run(
                ["/bin/bash", "-c", brix_checks.RAY, "ray", "job", "status", "run-1"],
                env={"PATH": directory},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(fallback.stdout.splitlines(), ["-m", "ray.scripts.scripts", "job", "status", "run-1"])

    @patch("brix_checks.os.killpg")
    @patch("brix_checks.subprocess.Popen")
    def test_timeout_is_bounded_failure(self, popen, killpg):
        process = popen.return_value.__enter__.return_value
        process.pid = 123
        process.communicate.side_effect = [subprocess.TimeoutExpired("ssh", 90), ("", "")]
        self.assertEqual(brix_checks.run(["ssh"]).returncode, 124)
        killpg.assert_called_once_with(123, brix_checks.signal.SIGKILL)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    @patch("brix_checks.run")
    def test_job_listing_uses_supported_cli_and_structured_sdk(self, run):
        brix_checks.Brix("cluster", "ns").jobs("owned-pool")
        command = run.call_args.args[0][-1]
        self.assertIn("job list", command)
        self.assertNotIn("--format", command)
        self.assertIn("JobSubmissionClient", command)

    def test_job_list_program_serializes_realistic_sdk_objects(self):
        import sys
        import types
        from contextlib import redirect_stdout
        from enum import Enum
        from io import StringIO

        class JobStatus(str, Enum):
            RUNNING = "RUNNING"

        sdk = types.ModuleType("ray.job_submission")
        sdk.JobSubmissionClient = Mock()
        sdk.JobSubmissionClient.return_value.list_jobs.return_value = [
            argparse.Namespace(submission_id="other", status=JobStatus.RUNNING)
        ]
        captured = StringIO()
        with patch.dict(sys.modules, {"ray": types.ModuleType("ray"), "ray.job_submission": sdk}):
            with redirect_stdout(captured):
                exec(brix_checks.JOB_LIST, {})
        self.assertEqual(json.loads(captured.getvalue()), [{"submission_id": "other", "status": "RUNNING"}])

    @patch("brix_checks.run")
    def test_pool_state_exact_match(self, run):
        brix = brix_checks.Brix("cluster", "ns")
        run.return_value = result("NAME STATUS\nowned-pool Paused\n")
        self.assertEqual(brix.pool_state("owned-pool"), "PAUSED")
        run.return_value = result("NAME STATUS\npaused Ready\n")
        self.assertEqual(brix.pool_state("paused"), "READY")
        run.return_value = result("NAME STATUS\nowned-pool-other Paused\n")
        self.assertEqual(brix.pool_state("owned-pool"), "MISSING")
        run.return_value = result(code=1)
        with self.assertRaises(RuntimeError):
            brix.pool_state("owned-pool")

    @patch("brix_checks.run")
    def test_pod_inventory_requires_owner_and_readiness(self, run):
        pod = {
            "metadata": {"name": "owned-pool-0", "ownerReferences": [{"kind": "Pool", "name": "owned-pool"}]},
            "status": {"conditions": [{"type": "Ready", "status": "True"}]},
        }
        brix = brix_checks.Brix("cluster", "ns")
        run.return_value = result(json.dumps({"items": [pod]}))
        self.assertEqual(brix.pods("owned-pool"), ["owned-pool-0"])
        pod["status"]["conditions"] = []
        run.return_value = result(json.dumps({"items": [pod]}))
        with self.assertRaises(RuntimeError):
            brix.pods("owned-pool")


class PreflightTests(unittest.TestCase):
    def environment(self, **overrides):
        return (
            dict(
                source="/root/code/verl/verl/__init__.py",
                head="a" * 40,
                wandb={key: True for key in ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY")},
            )
            | overrides
        )

    def brix(self):
        brix = Mock()
        brix.pods.return_value = ["owned-pool-0", "owned-pool-1"]
        brix.ssh.return_value = result(json.dumps(self.environment()))
        brix.ray.return_value = result("Resources\n 0.0/16.0 GPU\n")
        return brix

    def test_all_pods_and_gpu_total(self):
        brix = self.brix()
        self.assertEqual(preflight.check(args(nnodes=2), brix), 0)
        self.assertEqual(brix.ssh.call_count, 2)

    def test_wrong_editable_is_blocked_without_fix(self):
        brix = self.brix()
        brix.ssh.return_value = result(json.dumps(self.environment(source="/opt/verl-source/verl/__init__.py")))
        with self.assertRaisesRegex(RuntimeError, "--fix"):
            preflight.check(args(), brix)
        self.assertEqual(brix.ssh.call_count, 1)

    def test_fix_reinstalls_and_reprobes(self):
        brix = self.brix()
        brix.ssh.side_effect = [
            result(json.dumps(self.environment(source="/opt/verl-source/verl/__init__.py"))),
            result(),
            result(json.dumps(self.environment())),
            result(json.dumps(self.environment())),
        ]
        self.assertEqual(preflight.check(args(fix=True), brix), 0)
        self.assertIn(preflight.INSTALL, brix.ssh.call_args_list[1].args[1])

    def test_snapshot_mismatch_never_installs(self):
        brix = self.brix()
        brix.ssh.return_value = result(json.dumps(self.environment(head="b" * 40)))
        with self.assertRaisesRegex(RuntimeError, "Snapshot"):
            preflight.check(args(fix=True), brix)
        self.assertEqual(brix.ssh.call_count, 1)

    def test_missing_wandb_console_exception(self):
        brix = self.brix()
        brix.ssh.return_value = result(json.dumps(self.environment(wandb={"WANDB_API_KEY": False})))
        with self.assertRaisesRegex(RuntimeError, "W&B"):
            preflight.check(args(), brix)
        self.assertEqual(preflight.check(args(logger="console"), brix), 0)

    def test_insufficient_or_ambiguous_gpu_total(self):
        for capacity in ("0/0 GPU", "0/7 GPU", "", "0/8 GPU\n0/8 GPU"):
            brix = self.brix()
            brix.ray.return_value = result(capacity)
            with self.assertRaisesRegex(RuntimeError, "GPU total"):
                preflight.check(args(), brix)

    def test_failed_editable_repair_stops(self):
        brix = self.brix()
        brix.ssh.side_effect = [result(json.dumps(self.environment(source="/opt/verl-source/verl.py"))), result(code=1)]
        with self.assertRaisesRegex(RuntimeError, "installation failed"):
            preflight.check(args(fix=True), brix)
        brix.ray.assert_not_called()

    def test_failed_ray_or_missing_pods_stops(self):
        brix = self.brix()
        brix.pods.return_value = []
        with self.assertRaisesRegex(RuntimeError, "Not enough"):
            preflight.check(args(), brix)
        brix = self.brix()
        brix.ray.return_value = result(code=127)
        with self.assertRaisesRegex(RuntimeError, "ray status failed"):
            preflight.check(args(), brix)


if __name__ == "__main__":
    unittest.main()
