# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Offline fault injection: real sampling/settlement code, in-memory TQ/Ray boundaries.

No model, Ray cluster, GPU, external storage or network is required. Dependencies
unrelated to sampling are scoped stubs; production methods are imported unmodified.
"""

import asyncio
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


def load(name, path, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch, tmp_path):
    monkeypatch.delenv("VERL_ROLLOUT_STALL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("VERL_ROLLOUT_STALL_DIAG_DIR", str(tmp_path))
    # Do not import verl.__init__ (it initializes unrelated model/plugin dependencies).
    for name in ("verl", "verl.trainer", "verl.trainer.ppo", "verl.trainer.ppo.v1"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    helper = load("verl.trainer.ppo.v1.rollout_stall", "verl/trainer/ppo/v1/rollout_stall.py", monkeypatch)
    tq = types.ModuleType("transfer_queue")
    tq.KVBatchMeta = lambda **kwargs: types.SimpleNamespace(**kwargs)
    tq.rows, tq.calls = {}, []

    def kv_list():
        tq.calls.append("list")
        return {"train": dict(tq.rows)}

    def kv_clear(**kwargs):
        tq.calls.append(("clear", kwargs))

    async def kv_put(key, partition_id, tag):
        tq.rows.setdefault(key, {}).update(tag)

    tq.kv_list, tq.kv_clear, tq.async_kv_put = kv_list, kv_clear, kv_put
    monkeypatch.setitem(sys.modules, "transfer_queue", tq)
    skip = types.ModuleType("verl.utils.skip")
    skip.SkipManager = types.SimpleNamespace(annotate_tq=lambda **kwargs: lambda f: f)
    monkeypatch.setitem(sys.modules, skip.__name__, skip)
    replay = load("verl.trainer.ppo.v1.replay_buffer", "verl/trainer/ppo/v1/replay_buffer.py", monkeypatch)
    # Only boundary symbols needed to define/execute the TQ adapter are substituted.
    exports = {
        "ray": {"remote": lambda cls: cls},
        "torch": {"Tensor": type("Tensor", (), {})},
        "tensordict": {
            "NonTensorData": type("NonTensorData", (), {}),
            "NonTensorStack": type("NonTensorStack", (), {}),
            "TensorDict": dict,
        },
        "verl.experimental.agent_loop": {
            "AgentLoopManager": object,
            "AgentLoopWorker": object,
            "AgentLoopOutput": object,
            "get_trajectory_info": None,
        },
        "verl.utils.ray_utils": {"auto_await": lambda f: f},
        "verl.utils.tensordict_utils": {"list_of_dict_to_tensordict": None},
        "verl.utils.transferqueue_utils": {"async_kv_batch_put_verified": None},
    }
    for name, attrs in exports.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    agent = load("verl.trainer.ppo.v1.agent_loop_tq", "verl/trainer/ppo/v1/agent_loop_tq.py", monkeypatch)
    return helper, replay, agent, tq


def buffer(replay, **kwargs):
    return replay.ReplayBuffer(
        trainer_mode="sync",
        trainer_config={},
        max_off_policy_threshold=1,
        max_off_policy_strategy="wait",
        sampler_kwargs={},
        **kwargs,
    )


def populate(tq, status="finished"):
    tq.rows = {
        "u": {"is_prompt": True, "status": status, "global_steps": 7},
        "u_0_0": {"status": "success", "global_steps": 7},
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_normal_sampling_preserves_keys_tags_metrics_and_tq_calls(modules, monkeypatch, enabled):
    helper, replay, _, tq = modules
    if enabled:
        monkeypatch.setenv(helper.ENV, "600")
    else:
        monkeypatch.setattr(
            helper, "time", types.SimpleNamespace(monotonic=lambda: pytest.fail("disabled path read progress clock"))
        )
    populate(tq)
    rb = buffer(replay, stall_diagnostics=lambda uids: pytest.fail("normal path issued diagnostic RPC"))
    result, metrics = rb.sample(7, "train", 1)
    assert result.keys == ["u_0_0"]
    assert result.tags == [{"status": "success", "global_steps": 7}]
    assert metrics == {}
    assert tq.calls == ["list", ("clear", {"partition_id": "train", "keys": ["u"]})]


def test_default_disabled_can_wait_without_deadline_or_diagnostic_side_effects(modules, monkeypatch, tmp_path):
    helper, replay, _, tq = modules
    populate(tq, "running")
    rb = buffer(replay, stall_diagnostics=lambda uids: pytest.fail("disabled callback"))
    monkeypatch.setattr(replay, "StallWatch", lambda *a: pytest.fail("disabled watch constructed"))

    def finish(*args):
        tq.rows["u"]["status"] = "finished"
        return 0

    monkeypatch.setattr(rb, "_wait_for_next_poll", finish)
    result, _ = rb.sample(7, "train", 1)
    assert result.keys == ["u_0_0"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("shield_preprocessing", [False, True])
def test_running_one_timeout_captures_real_async_group_child_stack_and_fails_closed(
    modules, monkeypatch, tmp_path, capsys, shield_preprocessing
):
    helper, replay, agent, tq = modules
    monkeypatch.setenv(helper.ENV, "600")
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    async def run():
        worker = agent.AgentLoopWorkerTQBase.__new__(agent.AgentLoopWorkerTQBase)
        worker.background_tasks = set()
        worker.config = types.SimpleNamespace(
            actor_rollout_ref=types.SimpleNamespace(rollout=types.SimpleNamespace(n=1))
        )
        entered, never = asyncio.Event(), asyncio.Event()

        async def generate_row(row, request_id, server_id):
            entered.set()
            await never.wait()

        async def shared(row):
            task = asyncio.create_task(generate_row(row, "request-123", "server-456"))
            return await asyncio.shield(task)

        async def session(params, trajectory, trace, session_id, **kwargs):
            # Cover both segment gathers and the ASR _shared() shielding boundary.
            if shield_preprocessing:
                await shared(kwargs)
            else:
                await asyncio.gather(generate_row(kwargs, "request-123", "server-456"))

        worker._run_agent_loop = session
        prompt = {
            "uid": "u",
            "index": 19,
            "audio_path": "az://test/audio.wav",
            "asr_segments": [{"start": 1.0, "end": 2.0}],
            "global_steps": 7,
        }
        populate(tq, "running")
        tq.rows.update({f"done{i}": {"is_prompt": True, "status": "finished", "global_steps": 7} for i in range(1791)})
        root = asyncio.create_task(worker._run_prompt(prompt, {}, {"validate": False}))
        worker.background_tasks.add(root)
        await entered.wait()
        loop = asyncio.get_running_loop()

        def collect(uids):
            return asyncio.run_coroutine_threadsafe(worker.diagnose_stall(uids), loop).result(timeout=2)

        rb = buffer(replay, stall_diagnostics=collect)

        def poll(*args):
            clock[0] += 300
            return 0

        monkeypatch.setattr(rb, "_wait_for_next_poll", poll)
        try:
            with pytest.raises(helper.RolloutStallError, match="without retry"):
                await asyncio.to_thread(rb.sample, 7, "train", 1792)
            assert not root.done(), "diagnostic must not cancel/retry/settle the stalled group"
            assert tq.rows["u"]["status"] == "running"
            assert all(call == "list" for call in tq.calls), "timeout must not clear, drop or refill groups"
        finally:
            root.cancel()  # Test teardown only; production snapshot does not cancel.
            never.set()
            await asyncio.gather(root, return_exceptions=True)

    asyncio.run(run())
    report = json.loads(next(tmp_path.glob("replay-buffer-*.json")).read_text())
    assert report["running_uids"] == ["u"]
    assert report["tq_counts"] == {"pending": 0, "running": 1, "finished": 1791, "failure": 0}
    assert report["stage"] == "ReplayBuffer.sample"
    group = report["workers"]["groups"][0]
    assert group["prompt"]["index"] == 19
    assert group["prompt"]["audio_path"] == "az://test/audio.wav"
    assert group["prompt"]["asr_segments"] == [{"start": 1.0, "end": 2.0}]
    text = json.dumps(group)
    assert all(value in text for value in ["session_id", "generate_row", "request-123", "server-456", "line"])
    assert "VERL_ROLLOUT_STALL_EVIDENCE=" in capsys.readouterr().out
    assert next(tmp_path.glob("rollout-worker-*.json")).exists()


def test_terminal_progress_resets_deadline_even_when_terminal_count_stays_same(modules, monkeypatch, tmp_path):
    helper, _, _, _ = modules
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    watch = helper.StallWatch(600)
    clock[0] = 500
    watch.observe({"u"}, {"a"}, lambda: {})
    clock[0] = 1000
    watch.observe({"u"}, {"b"}, lambda: {})
    clock[0] = 1599
    watch.observe({"u"}, {"b"}, lambda: {})
    assert not list(tmp_path.iterdir())
    clock[0] = 1600
    with pytest.raises(helper.RolloutStallError):
        watch.observe({"u"}, {"b"}, lambda: {})


@pytest.mark.parametrize("failure", ["missing_metadata", "rpc_error", "disk_error", "evidence_error"])
def test_collection_failures_never_mask_fail_closed(modules, monkeypatch, tmp_path, failure):
    helper, _, _, _ = modules
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    def unavailable(uids):
        raise TimeoutError("worker unavailable")

    if failure == "disk_error":
        path = tmp_path / "not-a-directory"
        path.write_text("occupied")
        monkeypatch.setenv("VERL_ROLLOUT_STALL_DIAG_DIR", str(path))
    watch = helper.StallWatch(600, unavailable if failure == "rpc_error" else lambda uids: {})
    watch.observe({"u"}, set(), lambda: {})
    clock[0] = 600
    evidence = (
        (lambda: (_ for _ in ()).throw(ValueError("bad metadata"))) if failure == "evidence_error" else lambda: {}
    )
    with pytest.raises(helper.RolloutStallError):
        watch.observe({"u"}, set(), evidence)
    if failure != "disk_error":
        report = json.loads(next(tmp_path.glob("replay-buffer-*.json")).read_text())
        assert report["running_uids"] == ["u"]


def test_worker_exceptions_are_unconsumed_after_snapshot_and_discard_callback(modules, monkeypatch):
    helper, _, agent, _ = modules

    async def run():
        worker = agent.AgentLoopWorkerTQBase.__new__(agent.AgentLoopWorkerTQBase)
        worker.background_tasks = set()

        async def fail(*args, **kwargs):
            raise RuntimeError("injected callback failure")

        worker._run_prompt = fail
        worker.config = types.SimpleNamespace(
            actor_rollout_ref=types.SimpleNamespace(
                rollout=types.SimpleNamespace(temperature=0.8, top_p=0.9, top_k=-1, calculate_log_probs=True)
            )
        )

        async def trajectory_info(*args):
            return [{"validate": False}] * 2

        monkeypatch.setattr(agent, "get_trajectory_info", trajectory_info)
        monkeypatch.setenv(helper.ENV, "600")

        class Batch(dict):
            def __len__(self):
                return 2

        batch = Batch()
        for name, value in {"uid": "u", "index": 22, "global_steps": 7, "agent_name": "asr"}.items():
            field = agent.NonTensorData()
            field.data = value
            batch[name] = field
        await worker.generate_sequences(batch)
        tasks = list(worker.background_tasks)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not worker.background_tasks
        for task in tasks:
            assert task._log_traceback is True
            snapshot = helper.task_snapshot(task)
            assert snapshot["tasks"][0]["done"]
            assert task._log_traceback is True  # No task.exception()/result() consumed it.
        report = await worker.diagnose_stall(["u"])
        assert len(report["recent_exceptions"]) == 2
        assert all(error["prompt"]["index"] == 22 for error in report["recent_exceptions"])
        assert all(task._log_traceback for task in tasks)
        # Only test teardown retrieves these failures, after asserting original asyncio state.
        await asyncio.gather(*tasks, return_exceptions=True)

        never = asyncio.Event()
        worker._run_prompt = lambda *a, **k: never.wait()
        cancelled = asyncio.create_task(worker._diagnosed_run_prompt({"uid": "cancelled"}))
        worker.background_tasks.add(cancelled)
        cancelled.add_done_callback(worker.background_tasks.discard)
        await asyncio.sleep(0)
        cancelled.cancel()
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        await asyncio.sleep(0)
        assert not worker.background_tasks
        assert len(worker._stall_exceptions) == 2
        assert helper.task_snapshot(cancelled)["tasks"][0]["cancelled"]

    asyncio.run(run())


def test_manager_collects_available_workers_with_one_bounded_wait(modules, monkeypatch):
    _, _, agent, _ = modules
    manager = agent.AgentLoopManagerTQ.__new__(agent.AgentLoopManagerTQ)
    manager.agent_loop_workers = [types.SimpleNamespace(diagnose_stall=types.SimpleNamespace(remote=lambda uids: "r"))]
    calls = []

    def wait(requests, num_returns, timeout):
        calls.append((requests, num_returns, timeout))
        return [], requests

    monkeypatch.setattr(agent.ray, "wait", wait, raising=False)
    report = manager.collect_stall_diagnostics(["u"])
    assert calls == [(["r"], 1, 2.0)]
    assert report == {"reports": [], "unresponsive_workers": 1, "uncollected_ready_workers": 0, "truncated": False}


def test_metadata_and_artifacts_are_bounded_and_do_not_read_audio_or_tensors(modules, tmp_path):
    helper, _, _, _ = modules

    class Buffer:
        def __repr__(self):
            pytest.fail("read payload repr")

    value = helper.metadata(
        {"uid": "u", "audio": Buffer(), "audio_path": "x" * 100000, "index": Buffer(), "api_key": "never serialize"}
    )
    assert "audio" not in value and "api_key" not in value
    assert len(value["audio_path"]) == 1024
    helper.persist_evidence("bounded", {"huge": "x" * (helper.MAX_BYTES * 2)})
    path = next(tmp_path.glob("bounded-*.json"))
    assert path.stat().st_size <= helper.MAX_BYTES
    assert json.loads(path.read_text())["truncated"]


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "bad"])
def test_invalid_deadline_rejected(modules, monkeypatch, value):
    helper, _, _, _ = modules
    monkeypatch.setenv(helper.ENV, value)
    with pytest.raises(ValueError):
        helper.timeout_seconds()


@pytest.mark.parametrize("enabled", [False, True])
def test_real_rollout_dispatch_and_settlement_preserve_sampling_and_terminal_status(modules, monkeypatch, enabled):
    helper, _, agent, tq = modules
    if enabled:
        monkeypatch.setenv(helper.ENV, "600")

    async def run():
        worker = agent.AgentLoopWorkerTQBase.__new__(agent.AgentLoopWorkerTQBase)
        worker.background_tasks = set()
        worker.config = types.SimpleNamespace(
            actor_rollout_ref=types.SimpleNamespace(
                rollout=types.SimpleNamespace(temperature=0.8, top_p=0.9, top_k=-1, calculate_log_probs=True, n=1)
            )
        )
        seen = []

        async def trajectory_info(*args):
            return [{"validate": False}]

        monkeypatch.setattr(agent, "get_trajectory_info", trajectory_info)

        async def session(params, trajectory, trace, session_id, **kwargs):
            seen.append((params, session_id, kwargs["uid"]))

        worker._run_agent_loop = session

        class Batch(dict):
            def __len__(self):
                return 1

        batch = Batch()
        for name, value in {"uid": "u", "index": 11, "global_steps": 7, "agent_name": "asr"}.items():
            field = agent.NonTensorData()
            field.data = value
            batch[name] = field
        await worker.generate_sequences(batch)
        await asyncio.gather(*worker.background_tasks)
        await asyncio.sleep(0)
        assert seen == [
            ({"temperature": 0.8, "top_p": 0.9, "top_k": -1, "repetition_penalty": 1.0, "logprobs": True}, 0, "u")
        ]
        assert tq.rows["u"]["status"] == "finished"
        assert not worker.background_tasks
        assert not getattr(worker, "_stall_exceptions", [])

    asyncio.run(run())


def test_missing_worker_group_is_explicit_and_snapshot_is_persisted(modules, tmp_path):
    _, _, agent, _ = modules
    worker = agent.AgentLoopWorkerTQBase.__new__(agent.AgentLoopWorkerTQBase)
    worker.background_tasks = set()
    report = asyncio.run(worker.diagnose_stall(["missing"]))
    assert report["groups"] == [] and report["missing_uids"] == ["missing"]
    assert json.loads(next(tmp_path.glob("rollout-worker-*.json")).read_text())["missing_uids"] == ["missing"]


def test_broken_diagnostic_writer_cannot_replace_stall_error(modules, monkeypatch):
    helper, _, _, _ = modules
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    watch = helper.StallWatch(600)

    def broken(*args):
        raise OSError("diagnostic writer failed")

    monkeypatch.setattr(helper, "persist_evidence", broken)
    watch.observe({"u"}, set(), lambda: {})
    clock[0] = 600
    with pytest.raises(helper.RolloutStallError):
        watch.observe({"u"}, set(), lambda: {})


def test_metadata_budget_preserves_primary_identifiers_and_cpu_scalar_index(modules):
    import numpy as np

    helper, _, _, _ = modules
    value = helper.metadata(
        {"uid": "u", "session_id": 0, "index": np.int64(37), "asr_segments": [{"audio_path": "x" * 10000}] * 1000}
    )
    assert value["uid"] == "u" and value["session_id"] == 0 and value["index"] == 37
    assert len(json.dumps(value)) < 10000


def test_escaped_oversize_evidence_remains_valid_json_under_file_limit(modules, tmp_path):
    helper, _, _, _ = modules
    helper.persist_evidence("escaped", {"large": '\\"' * helper.MAX_BYTES})
    path = next(tmp_path.glob("escaped-*.json"))
    assert path.stat().st_size <= helper.MAX_BYTES
    assert json.loads(path.read_text())["truncated"]


def test_raw_failure_progress_is_seen_before_sync_refill_continue(modules, monkeypatch):
    helper, replay, _, tq = modules
    monkeypatch.setenv(helper.ENV, "600")
    clock, generation = [0.0], [0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    tq.rows = {"u": {"is_prompt": True, "status": "running", "global_steps": 7}}
    calls = []

    def refill(count):
        calls.append(count)
        tq.rows.pop(f"failed{generation[0]}")
        generation[0] += 1
        clock[0] += 500
        if generation[0] < 5:
            tq.rows[f"failed{generation[0]}"] = {"is_prompt": True, "status": "failure", "global_steps": 7}

    rb = buffer(replay, refill_fn=refill, sync_refill_failed_groups=True, gen_batch_size=1)

    def poll(*args):
        if not calls:
            # First record the long-lived running group before any failures/refills.
            clock[0] = 500
            tq.rows["failed0"] = {"is_prompt": True, "status": "failure", "global_steps": 7}
        else:
            # The last failure was 500s ago; completion arrives before its 600s deadline.
            clock[0] += 100
            tq.rows["u"]["status"] = "finished"
            tq.rows["u_0_0"] = {"status": "success", "global_steps": 7}
        return 0

    monkeypatch.setattr(rb, "_wait_for_next_poll", poll)
    batch, _ = rb.sample(7, "train", 1)
    assert batch.keys == ["u_0_0"] and calls == [1] * 5
    assert clock[0] == 3100


def test_pending_declines_and_running_admission_are_real_first_step_progress(modules, monkeypatch):
    helper, _, _, _ = modules
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    watch = helper.StallWatch(600)
    watch.observe(set(), set(), lambda: {}, pending={"a", "b", "c"})
    for tick, pending, running in [(500, {"b", "c"}, {"a"}), (1000, {"c"}, {"a", "b"}), (1500, set(), {"a", "b", "c"})]:
        clock[0] = tick
        watch.observe(running, set(), lambda: {}, pending=pending)
    clock[0] = 2099
    watch.observe({"a", "b", "c"}, set(), lambda: {})
    clock[0] = 2100
    with pytest.raises(helper.RolloutStallError):
        watch.observe({"a", "b", "c"}, set(), lambda: {})


@pytest.mark.parametrize("blocked", ["stdout", "filesystem", "collector"])
def test_blocked_diagnostics_have_hard_end_to_end_wall_bound(modules, monkeypatch, blocked):
    helper, _, _, _ = modules
    clock = [0.0]
    monkeypatch.setattr(helper, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    assert helper.IO_SECONDS == 2.0 and helper.FAIL_CLOSED_SECONDS == 8.0
    monkeypatch.setattr(helper, "IO_SECONDS", 0.05)
    monkeypatch.setattr(helper, "FAIL_CLOSED_SECONDS", 0.15)
    release, entered = threading.Event(), threading.Event()
    watchdog = threading.Timer(1.0, release.set)  # Prevent a broken implementation from hanging pytest.
    watchdog.daemon = True
    watchdog.start()

    def block(*args, **kwargs):
        entered.set()
        release.wait()  # Intentionally unbounded until test teardown.

    if blocked == "stdout":
        monkeypatch.setattr(helper, "print", block, raising=False)
    elif blocked == "filesystem":
        monkeypatch.setattr(helper.Path, "write_text", block)
    watch = helper.StallWatch(600, block if blocked == "collector" else None)
    watch.observe({"u"}, set(), lambda: {})
    clock[0] = 600
    start = time.monotonic()
    try:
        with pytest.raises(helper.RolloutStallError):
            watch.observe({"u"}, set(), lambda: {})
        assert entered.is_set()
        assert time.monotonic() - start < 0.7
    finally:
        watchdog.cancel()
        release.set()
        watchdog.join(timeout=1)
        for worker in threading.enumerate():
            if worker.name == "rollout-stall-evidence":
                worker.join(timeout=1)
    assert not any(t.name == "rollout-stall-evidence" for t in threading.enumerate())


def test_manager_ray_get_errors_are_isolated_and_explicitly_timed(modules, monkeypatch):
    _, _, agent, _ = modules
    manager = agent.AgentLoopManagerTQ.__new__(agent.AgentLoopManagerTQ)
    manager.agent_loop_workers = [
        types.SimpleNamespace(diagnose_stall=types.SimpleNamespace(remote=lambda uids: "r")) for _ in range(3)
    ]
    monkeypatch.setattr(agent.ray, "wait", lambda requests, **kwargs: (requests, []), raising=False)
    calls = []

    def get(request, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise RuntimeError("actor died")
        return {"groups": []}

    monkeypatch.setattr(agent.ray, "get", get, raising=False)
    report = manager.collect_stall_diagnostics(["u"])
    assert calls == [2.0] * 3
    assert len(report["reports"]) == 3
    assert all("collection_error" in r for r in report["reports"][:2])
    assert report["reports"][2] == {"groups": []}


def dense_small_leaves():
    return {str(i): [{str(k): k for k in range(64)} for _ in range(16)] for i in range(64)}


@pytest.mark.parametrize("limit", [16 * 1024, 64 * 1024, 512 * 1024])
def test_dense_small_leaves_respect_exact_default_json_budget(modules, limit):
    helper, _, _, _ = modules
    dense = dense_small_leaves()
    assert len(json.dumps(dense, ensure_ascii=True).encode("utf-8")) > limit
    report = helper.bounded_payload(dense, limit)
    assert report["truncated"]
    assert len(json.dumps(report, ensure_ascii=True).encode("utf-8")) <= limit
    # Check construction accounting itself, without a second bounding pass.
    budget = helper.JsonBudget(limit)
    copied = budget.copy(dense)
    assert len(json.dumps(copied, ensure_ascii=True).encode("utf-8")) <= limit - 128 - budget.remaining


def test_dense_trajectory_tags_and_manual_container_accounting(modules):
    helper, _, _, _ = modules
    tags = {f"uid0_{i}": {str(k): k for k in range(64)} for i in range(64)}
    report = helper.trajectory_tags(tags, {"uid0"})
    assert report["items"] and report["truncated"]
    assert len(json.dumps(report, ensure_ascii=True).encode("utf-8")) <= helper.TAG_BYTES
    budget = helper.JsonBudget(4096)
    report = budget.copy({"tasks": []})
    for i in range(64):
        record = budget.copy({"frames": []})
        if not isinstance(record, dict) or "frames" not in record:
            break
        frame = budget.copy({str(k): k for k in range(8)})
        if not isinstance(frame, dict):
            break
        budget.field(frame, "row", {str(i): i})
        budget.append_copied(record["frames"], frame)
        budget.append_copied(report["tasks"], record)
    assert len(json.dumps(report, ensure_ascii=True).encode("utf-8")) <= 4096 - 128 - budget.remaining


@pytest.mark.parametrize("dense", [False, True], ids=["large-strings", "dense-small-leaves"])
def test_sixteen_groups_deep_stacks_large_tags_and_32_worker_aggregate_are_bounded(
    modules, monkeypatch, tmp_path, dense
):
    helper, _, agent, _ = modules

    async def run():
        worker = agent.AgentLoopWorkerTQBase.__new__(agent.AgentLoopWorkerTQBase)
        worker.background_tasks = set()
        entered, never = [0], asyncio.Event()
        huge = {"audio_path": "\u4e2d" * 100000, "extra_info": {"sample_id": "x" * 100000}}
        if dense:
            huge = {key: i for i, key in enumerate(sorted(helper.FIELDS))}
            huge["extra_info"] = {key: list(range(16)) for key in sorted(helper.FIELDS)}

        async def deep(prompt, depth):
            if depth:
                return await deep(prompt, depth - 1)
            entered[0] += 1
            await never.wait()

        uids = [f"uid{i}" for i in range(16)]
        tasks = [asyncio.create_task(deep({**huge, "uid": uid, "index": i}, 11)) for i, uid in enumerate(uids)]
        worker.background_tasks.update(tasks)
        await asyncio.sleep(0)
        assert entered[0] == 16
        try:
            report = await worker.diagnose_stall(uids)
            size = len(json.dumps(report, ensure_ascii=True).encode())
            assert size <= helper.WORKER_BYTES
            assert report["truncated"]
            assert any(g.get("tasks") for g in report["groups"])
            for path in tmp_path.glob("rollout-worker-*.json"):
                assert path.stat().st_size <= helper.WORKER_BYTES
            return report
        finally:
            never.set()
            await asyncio.gather(*tasks)

    report = asyncio.run(run())
    huge_tag = "x" * 100000
    tags = {f"uid0_0_{i}": {"huge": huge_tag} for i in range(1000)}
    if dense:
        tags = {f"uid0_0_{i}": {str(k): k for k in range(64)} for i in range(64)}
    tag_report = helper.trajectory_tags(tags, {"uid0"})
    assert len(tag_report["items"]) <= 64
    assert len(json.dumps(tag_report).encode()) <= helper.TAG_BYTES
    manager = agent.AgentLoopManagerTQ.__new__(agent.AgentLoopManagerTQ)
    manager.agent_loop_workers = [
        types.SimpleNamespace(diagnose_stall=types.SimpleNamespace(remote=lambda uids: "r")) for _ in range(32)
    ]
    monkeypatch.setattr(agent.ray, "wait", lambda requests, **kwargs: (requests, []), raising=False)
    monkeypatch.setattr(agent.ray, "get", lambda request, timeout: report, raising=False)
    aggregate = manager.collect_stall_diagnostics(["uid0"])
    assert len(json.dumps(aggregate, ensure_ascii=True).encode()) < helper.MAX_BYTES
    helper.persist_evidence("stress-driver", {"workers": aggregate, "tq_trajectory_tags": tag_report})
    file = next(tmp_path.glob("stress-driver-*.json"))
    assert file.stat().st_size <= helper.MAX_BYTES
    json.loads(file.read_text())
    # Independently saturate persistence with the reviewer's small-leaf counterexample.
    helper.persist_evidence("stress-dense", dense_small_leaves())
    dense_file = next(tmp_path.glob("stress-dense-*.json"))
    assert dense_file.stat().st_size <= helper.MAX_BYTES
    assert json.loads(dense_file.read_text())["truncated"]
