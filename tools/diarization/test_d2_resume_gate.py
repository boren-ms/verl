"""Researcher 批准的 s5 恢复必须保留八卡模型、优化器和 DataLoader 游标。"""

import json
from types import SimpleNamespace

import d2_run_train as runner
import pytest
import torch
from d2_run_train import validate_s5_resume


@pytest.mark.parametrize("fault", [None, "missing_optimizer", "wrong_cursor"])
def test_s5_resume_requires_complete_eight_rank_state(tmp_path, fault):
    checkpoint = tmp_path / "global_step_5"
    checkpoint.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("5\n")
    for rank in range(8):
        for prefix in ("model", "optim", "extra_state"):
            (checkpoint / f"{prefix}_world_size_8_rank_{rank}.pt").write_bytes(b"nonempty")
        torch.save({"_num_yielded": 6 if rank == 7 and fault == "wrong_cursor" else 5}, checkpoint / f"data_{rank}.pt")
    if fault == "missing_optimizer":
        (checkpoint / "optim_world_size_8_rank_7.pt").unlink()
    if fault:
        with pytest.raises(ValueError):
            validate_s5_resume(tmp_path)
    else:
        validate_s5_resume(tmp_path)


@pytest.mark.parametrize("fault", ["checkpoint_marker", "popen"])
def test_failed_resume_launch_preserves_kl_gate(tmp_path, monkeypatch, fault):
    (tmp_path / "selection").mkdir()
    (tmp_path / "sampling-complete.json").write_text("{}")
    (tmp_path / "selection/summary.json").write_text(json.dumps({"retained": 1165, "training_allowed": True}))
    directory = tmp_path / "train"
    directory.mkdir()
    stop = {"step": 5, "reason": "KL", "train/seed_KL": 0.0042}
    (directory / "stop.json").write_text(json.dumps(stop))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("RCALL_JOB_NAME", "diar-d123-n1-critical")
    monkeypatch.setattr(runner, "validate_s5_resume", lambda _: None)
    if fault == "checkpoint_marker":
        (directory / "checkpoint-writing.json").write_text("{}")
    else:

        def fail(*args, **kwargs):
            raise OSError("launch failed")

        monkeypatch.setattr(runner.subprocess, "Popen", fail)
    with pytest.raises((ValueError, OSError)):
        runner.main(SimpleNamespace(resume_kl_s5=True, pause_at=25))
    assert json.loads((directory / "stop.json").read_text()) == stop
    with pytest.raises(ValueError, match="Cannot resume"):
        runner.main(SimpleNamespace(resume_kl_s5=False, pause_at=50))
