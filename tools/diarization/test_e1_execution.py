"""执行门回归：不能跳中检、隐式换恢复点、或在同步保存中强停。"""

import fcntl
import io
import json
import signal
import sys
from types import SimpleNamespace

import e1_run_train as run
import pytest


@pytest.fixture
def state(tmp_path, monkeypatch):
    root = tmp_path / "e1"
    root.mkdir()
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "validate_resume", lambda *_: None)
    directory = root / "train"
    directory.mkdir()
    guard = root / "evaluation/s025"
    guard.mkdir(parents=True)
    (guard / "quality-guard.json").write_text(json.dumps({"step": 25, "stop": False}))
    return directory


def checkpoint(directory, step, receipt=True):
    (directory / "latest_checkpointed_iteration.txt").write_text(str(step))
    if receipt:
        (directory / "stop.json").write_text(json.dumps({"step": step, "reason": "offline_evaluation"}))


@pytest.mark.parametrize("step,target", [(0, 50), (25, 100), (25, 221), (50, 221)])
def test_cannot_skip_evaluation_stage(state, step, target):
    if step:
        checkpoint(state, step)
    with pytest.raises(ValueError, match="Cannot skip"):
        run.resume_step(state, target)


def test_double_decode_receipt_needed_before_advancing(state):
    checkpoint(state, 50)
    with pytest.raises(FileNotFoundError):
        run.resume_step(state, 100)
    directory = run.ROOT / "evaluation/s050"
    directory.mkdir()
    receipt = {"step": 50, "decodes": 1, "datasets": ["ami-dev", "alimeeting-eval"]}
    path = directory / "complete.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="double-decode"):
        run.resume_step(state, 100)
    receipt["decodes"] = 2
    path.write_text(json.dumps(receipt))
    assert run.resume_step(state, 100) == 50


def test_missing_stop_can_only_reconstruct_same_boundary(state):
    checkpoint(state, 25, receipt=False)
    assert run.resume_step(state, 25) == 25
    with pytest.raises(ValueError, match="Missing boundary receipt"):
        run.resume_step(state, 50)


def test_interrupted_intermediate_save_can_rebuild_its_receipt(state):
    checkpoint(state, 75, receipt=False)
    assert run.resume_step(state, 75) == 75
    with pytest.raises(ValueError, match="Missing boundary receipt"):
        run.resume_step(state, 100)


def test_remote_tracker_cannot_override_local_checkpoint(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "blobfile", SimpleNamespace(exists=lambda _: True, BlobFile=lambda *_: io.StringIO("25"))
    )
    with pytest.raises(ValueError, match="restore the complete explicit"):
        run.verify_remote_step(0)
    run.verify_remote_step(25)


def test_budget_stop_waits_for_checkpoint_lock(state, monkeypatch):
    calls = []
    monkeypatch.setattr(run.os, "killpg", lambda *args: calls.append(args))
    process = SimpleNamespace(pid=1234, wait=lambda **_: None)
    with (state / "checkpoint.lock").open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        assert run.stop_outside_checkpoint(process, state) is False
        assert calls == []
    assert run.stop_outside_checkpoint(process, state) is True
    assert calls == [(1234, signal.SIGTERM)]


def test_guard_must_match_live_allocation_and_short_lease(state, monkeypatch):
    monkeypatch.setattr(run, "budget", lambda: 1.0)
    parent = run.ROOT.parent
    (parent / "budget-limit.json").write_text(json.dumps({"pod_uid": "new-pod"}))
    receipt = {
        "pool": "diar-d123-n1-critical",
        "pod_uid": "old-pod",
        "terminal_pause_verified": True,
        "active_job_preserved": True,
        "lease_expires_epoch": 1100,
        "idle_pause_seconds": 960,
    }
    path = parent / "guard-ready.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="current-pod"):
        run.verify_guard(now=1000)
    receipt["pod_uid"] = "new-pod"
    path.write_text(json.dumps(receipt))
    run.verify_guard(now=1000)
    with pytest.raises(ValueError, match="current-pod"):
        run.verify_guard(now=1200)
