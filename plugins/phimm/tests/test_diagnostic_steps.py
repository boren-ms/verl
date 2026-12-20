"""核对短诊断保留原 scheduler horizon，真实 fit 只执行指定次数。"""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]


class Options(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


def diagnostic_trainer(steps):
    recipe = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    methods = {node.name: node for node in ast.walk(ast.parse(recipe.read_text())) if isinstance(node, ast.FunctionDef)}
    selected = [methods[name] for name in ("_validate_diagnostic_run", "on_train_begin", "_should_stop_training")]
    definition = ast.ClassDef(
        name="Trainer",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=selected,
        decorator_list=[],
    )

    class Parent:
        def on_train_begin(self):
            return None

        def _should_stop_training(self):
            return False

    namespace = {"Parent": Parent}
    module = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    exec(compile(module, str(recipe), "exec"), namespace)
    trainer = namespace["Trainer"]()
    trainer.config = Options(
        asr={"diagnostic_steps": steps, "detailed_rollout_dump": True, "full_batch_actor_update": True},
        trainer=Options(
            project_name="test",
            experiment_name="diagnostic",
            logger=[],
            total_epochs=1,
            resume_mode="resume_path",
            resume_from_path="/checkpoint/global_step_26",
            save_freq=-1,
            test_freq=-1,
            val_before_train=False,
            rollout_data_dir="/diagnostic-dump",
        ),
        global_profiler=Options(steps=None),
    )
    trainer.trainer_mode = "sync"
    trainer.total_training_steps = 426
    trainer.global_steps = 26
    trainer.steps_per_epoch = 426
    return trainer


@pytest.mark.parametrize("steps,expected", [(0, range(27, 427)), (3, range(27, 30))])
def test_real_fit_preserves_horizon_and_stops_after_exact_updates(steps, expected):
    trainer = diagnostic_trainer(steps)
    path = ROOT / "verl/trainer/ppo/v1/trainer_base.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "fit"
    )
    namespace = {
        "AgentLoopManager": object,
        "KVBatchMeta": object,
        "SkipManager": Mock(),
        "Tracking": Mock(),
        "OmegaConf": Mock(),
        "ValidationGenerationsLogger": Mock(),
        "DapoFilteredRewardTableLogger": Mock(),
        "tqdm": Mock(),
        "marked_timer": lambda *args, **kwargs: nullcontext(),
        "tq": Mock(),
        "DAPO_FILTERED_REWARD_COUNTS_KEY": "counts",
        "pprint": Mock(),
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    for name in (
        "_reissue_inflight_prompts",
        "on_step_begin",
        "_start_profiling",
        "_stop_profiling",
        "on_step_end",
        "_compute_metrics",
        "_shutdown_dump_executor",
        "on_train_end",
        "_save_checkpoint",
        "_validate",
        "_log_rollout_data",
    ):
        setattr(trainer, name, Mock())
    trainer._consume_sync_metrics = Mock(return_value={})
    updated = []
    scheduler = Mock()
    optimizer = Mock()

    def update(metrics, timing):
        assert trainer.total_training_steps == 426
        updated.append(trainer.global_steps)
        optimizer.step()
        scheduler.step()
        return Options(keys=[], partition_id="train")

    trainer.step = update
    namespace["fit"](trainer, Mock())
    assert updated == list(expected)
    assert optimizer.step.call_count == len(expected)
    assert scheduler.step.call_count == len(expected)
    assert trainer._log_rollout_data.call_count == len(expected)
    trainer._save_checkpoint.assert_not_called()
    trainer._validate.assert_not_called()
    trainer._shutdown_dump_executor.assert_called_once()
    assert trainer.total_training_steps == 426


@pytest.mark.parametrize(
    "field,value",
    [
        ("save_freq", 1),
        ("test_freq", 1),
        ("val_before_train", True),
        ("val_only", True),
        ("resume_mode", "auto"),
        ("resume_from_path", None),
        ("rollout_data_dir", None),
    ],
)
def test_diagnostics_reject_saves_validation_and_missing_resume(field, value):
    trainer = diagnostic_trainer(3)
    setattr(trainer.config.trainer, field, value)
    with pytest.raises(ValueError, match="exact resume"):
        trainer._validate_diagnostic_run()


@pytest.mark.parametrize("steps", [-1, True, 1.5])
def test_diagnostic_budget_requires_nonnegative_integer(steps):
    with pytest.raises(ValueError, match="nonnegative integer"):
        diagnostic_trainer(steps)._validate_diagnostic_run()


def test_diagnostic_updates_cannot_cross_scheduler_horizon():
    trainer = diagnostic_trainer(3)
    trainer.global_steps = 425
    with pytest.raises(ValueError, match="scheduler horizon"):
        trainer.on_train_begin()
