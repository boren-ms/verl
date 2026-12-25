"""获批的lr分叉恢复保留Adam矩，不能被旧scheduler覆盖，也不能绕过s25。"""

import copy
import json
from types import SimpleNamespace

import d2_run_train as runner
import pytest
import torch
from d2_sft import restore_constant_lr


def test_real_adam_checkpoint_lr_override_preserves_moments_and_schedule():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=3e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    for _ in range(5):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        scheduler.step()
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    saved_scheduler = copy.deepcopy(scheduler.state_dict())
    replacement = torch.nn.Parameter(torch.tensor([1.0]))
    resumed = torch.optim.AdamW([replacement], lr=1e-6)
    schedule = torch.optim.lr_scheduler.LambdaLR(resumed, lambda _: 1)
    resumed.load_state_dict(saved_optimizer)
    schedule.load_state_dict(saved_scheduler)
    assert resumed.param_groups[0]["lr"] == 3e-6
    before = copy.deepcopy(resumed.state_dict()["state"])
    engine = SimpleNamespace(optimizer=resumed, lr_scheduler=schedule)
    restore_constant_lr(engine, 5)
    after = resumed.state_dict()["state"]
    for key in before[0]:
        torch.testing.assert_close(before[0][key], after[0][key], rtol=0, atol=0)
    assert after[0]["step"].item() == 5
    replacement.grad = torch.ones_like(replacement)
    resumed.step()
    schedule.step()
    assert resumed.param_groups[0]["lr"] == schedule.get_last_lr()[0] == 1e-6
    restore_constant_lr(engine, 25)
    resumed.param_groups[0]["lr"] = 3e-6
    with pytest.raises(ValueError, match="learning rate"):
        restore_constant_lr(engine, 25)


@pytest.mark.parametrize("quality_stop,pause", [(True, 25), (False, 50)])
def test_lr_branch_requires_quality_pass_and_first_s25(tmp_path, monkeypatch, quality_stop, pause):
    (tmp_path / "selection").mkdir()
    (tmp_path / "sampling-complete.json").write_text("{}")
    (tmp_path / "selection/summary.json").write_text(json.dumps({"retained": 1165, "training_allowed": True}))
    analysis = tmp_path / "analysis/s012"
    analysis.mkdir(parents=True)
    (analysis / "comparisons.json").write_text(json.dumps({"step": 12, "quality_guard": {"stop": quality_stop}}))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("RCALL_JOB_NAME", "diar-d123-n1-critical")
    with pytest.raises(ValueError, match="quality guard|s25"):
        runner.main(SimpleNamespace(lr1e6_rerun=True, pause_at=pause, resume_kl_s5=False))


def checkpoint(directory, step):
    target = directory / f"global_step_{step}"
    target.mkdir(parents=True)
    for rank in range(8):
        for prefix in ("model", "optim", "extra_state"):
            (target / f"{prefix}_world_size_8_rank_{rank}.pt").write_bytes(b"original-state")
        torch.save({"_num_yielded": step}, target / f"data_{rank}.pt")
    (directory / "latest_checkpointed_iteration.txt").write_text(str(step))
    return target


def test_s5_branch_cannot_write_back_to_original_checkpoint(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / "train", 5)
    branch = tmp_path / "lr1e6/train"
    branch.mkdir(parents=True)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert runner.prepare_lr1e6_checkpoint(branch, 25) == 5
    copied = branch / "global_step_5/model_world_size_8_rank_0.pt"
    assert copied.stat().st_ino != (source / copied.name).stat().st_ino
    copied.write_bytes(b"budget-save-at-five")
    assert (source / copied.name).read_bytes() == b"original-state"


def test_committed_s25_without_receipt_rebuilds_same_boundary(tmp_path, monkeypatch):
    branch = tmp_path / "lr1e6/train"
    checkpoint(branch, 25)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert runner.prepare_lr1e6_checkpoint(branch, 25) == 25
    assert not (branch / "stop.json").exists()
    with pytest.raises(ValueError, match="without advancing"):
        runner.prepare_lr1e6_checkpoint(branch, 50)


def test_existing_s5_link_is_rejected(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / "train", 5)
    branch = tmp_path / "lr1e6/train"
    branch.mkdir(parents=True)
    (branch / "global_step_5").symlink_to(source, target_is_directory=True)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="must not link"):
        runner.prepare_lr1e6_checkpoint(branch, 25)
