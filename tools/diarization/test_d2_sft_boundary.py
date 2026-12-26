"""真实 fit 的恢复入口不得越过离线中检或预算边界。"""

import json
from types import SimpleNamespace

import pytest
from d2_sft import D2Trainer
from omegaconf import OmegaConf


@pytest.mark.parametrize(
    "step,pause,budget,reason",
    [
        (5, 5, 2, "offline_evaluation"),
        (6, 5, 2, "offline_evaluation"),
        (25, 30, 60.01, "budget"),
        (0, 5, 60.01, "budget"),
        (50, 50, 2, "complete"),
    ],
)
def test_restored_boundary_returns_before_touching_dataloader(tmp_path, step, pause, budget, reason):
    trainer = object.__new__(D2Trainer)
    trainer.rank = 1
    trainer.resume_global_step = step
    trainer.total_training_steps = 50
    trainer.train_dataset = range(400)
    trainer.config = OmegaConf.create(
        {"trainer": {"default_local_dir": str(tmp_path), "pause_at": pause, "expected_resume_step": None}}
    )
    trainer.model_config = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    trainer._budget = lambda: budget
    stops = []
    trainer._stop = lambda *args, **kwargs: stops.append((args, kwargs))
    trainer.fit()
    assert stops[0][0][1:3] == (step, reason)
    assert stops[0][1]["save"] is False


@pytest.mark.parametrize("step", [0, 25])
def test_budget_stop_receipt_includes_zero_step(tmp_path, step):
    trainer = object.__new__(D2Trainer)
    trainer.rank = 0
    saved = []
    trainer._save_checkpoint = saved.append
    trainer._stop(tmp_path, step, "budget", {"budget/gpu_h": 60.01})
    assert json.loads((tmp_path / "stop.json").read_text())["step"] == step
    assert saved == ([step] if step else [])
