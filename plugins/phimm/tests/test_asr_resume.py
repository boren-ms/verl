"""Exercise the production ASR resume method without the distributed runtime."""

import ast
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def resume_fixture(reset):
    path = Path(__file__).parents[1] / "src/recipe/phimm/agentic/trainer.py"
    definition = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    definition.body = [
        node
        for node in definition.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_load_checkpoint", "_validate_reset_schedule"}
    ]
    namespace = {
        "json": json,
        "bf": Mock(),
        "torch": Mock(),
        "copy_to_local": Mock(return_value="local-data.pt"),
        "_tq_supports_checkpoint": Mock(return_value=True),
        "tq": Mock(),
        "Path": Path,
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    trainer = namespace["ASRTrainerMixin"]()
    trainer.config = SimpleNamespace(
        asr={"reset_dataloader_on_resume": reset},
        trainer=SimpleNamespace(
            default_hdfs_dir="az://account/new-run",
            resume_mode="resume_path",
            resume_from_path="az://account/old-run/global_step_200",
            total_epochs=1,
        ),
    )
    trainer.actor_rollout_wg = Mock()
    trainer.train_dataloader = Mock()
    trainer.use_critic = False
    trainer.trainer_mode = "sync"
    trainer.steps_per_epoch = 426
    trainer.total_training_steps = 426
    namespace["torch"].load.return_value = {"_snapshot": {"_snapshot_step": 200}}
    return trainer, namespace


@pytest.mark.parametrize("reset", [False, True])
def test_remote_resume_preserves_actor_state_and_optionally_resets_data(reset, capsys):
    trainer, namespace = resume_fixture(reset)
    trainer._load_checkpoint()
    assert trainer.global_steps == 200
    trainer.actor_rollout_wg.load_checkpoint.assert_called_once_with(
        local_path="az://account/old-run/global_step_200/actor", del_local_after_load=False
    )
    record = json.loads(capsys.readouterr().out.removeprefix("ASR_RESUME_STATE="))
    assert record["dataloader_state_restored"] is not reset
    if reset:
        namespace["torch"].load.assert_not_called()
        namespace["copy_to_local"].assert_not_called()
        trainer.train_dataloader.load_state_dict.assert_not_called()
    else:
        namespace["torch"].load.assert_called_once_with("local-data.pt", weights_only=False)
        trainer.train_dataloader.load_state_dict.assert_called_once_with({"_snapshot": {"_snapshot_step": 200}})
    namespace["tq"].load_checkpoint.assert_not_called()


@pytest.mark.parametrize(
    "field,value", [("resume_mode", "auto"), ("resume_from_path", "/tmp/global_step_200"), ("default_hdfs_dir", None)]
)
def test_reset_rejects_unsupported_resume_before_loading_actor(field, value):
    trainer, _ = resume_fixture(True)
    setattr(trainer.config.trainer, field, value)
    with pytest.raises(ValueError, match="requires"):
        trainer._load_checkpoint()
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()


def test_reset_rejects_async_queue_restore():
    trainer, _ = resume_fixture(True)
    trainer.trainer_mode = "colocate_async"
    with pytest.raises(ValueError, match="synchronous"):
        trainer._load_checkpoint()
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()


@pytest.mark.parametrize("steps_per_epoch,total_epochs", [(226, 1), (100, 2), (0, 100)])
def test_reset_rejects_insufficient_epoch_capacity_before_loading_actor(steps_per_epoch, total_epochs):
    trainer, _ = resume_fixture(True)
    trainer.steps_per_epoch = steps_per_epoch
    trainer.config.trainer.total_epochs = total_epochs
    with pytest.raises(ValueError, match="steps_per_epoch"):
        trainer._load_checkpoint()
    trainer.actor_rollout_wg.load_checkpoint.assert_not_called()


@pytest.mark.parametrize("steps_per_epoch,total_epochs", [(226, 2), (100, 5), (426, 1)])
def test_reset_accepts_epoch_capacity_covering_absolute_target(steps_per_epoch, total_epochs):
    trainer, _ = resume_fixture(True)
    trainer.steps_per_epoch = steps_per_epoch
    trainer.config.trainer.total_epochs = total_epochs
    trainer._load_checkpoint()
    assert trainer.global_steps == 200


def test_default_resume_does_not_add_epoch_constraint():
    trainer, _ = resume_fixture(False)
    trainer.steps_per_epoch = 100
    trainer._load_checkpoint()
    assert trainer.global_steps == 200


@pytest.mark.parametrize("steps_per_epoch,total_epochs", [(226, 2), (426, 1), (100, 5)])
def test_reset_runs_production_fit_to_step_426(steps_per_epoch, total_epochs):
    trainer, _ = resume_fixture(True)
    trainer.steps_per_epoch = steps_per_epoch
    options = trainer.config.trainer
    options.total_epochs = total_epochs
    options.project_name = "test"
    options.experiment_name = "resume"
    options.logger = []
    options.save_freq = 0
    options.test_freq = 0
    options.val_before_train = False
    options.get = lambda name, default=None: getattr(options, name, default)
    trainer.config.global_profiler = SimpleNamespace(steps=None)
    trainer._load_checkpoint()

    path = Path(__file__).resolve().parents[3] / "verl/trainer/ppo/v1/trainer_base.py"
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
        "on_train_begin",
        "on_step_begin",
        "_start_profiling",
        "_stop_profiling",
        "on_step_end",
        "_compute_metrics",
        "_shutdown_dump_executor",
        "on_train_end",
    ):
        setattr(trainer, name, Mock())
    trainer._should_stop_training = Mock(return_value=False)
    trainer._consume_sync_metrics = Mock(return_value={})
    updated_steps = []

    def update(metrics, timing):
        updated_steps.append(trainer.global_steps)
        return SimpleNamespace(keys=[], partition_id="train")

    trainer.step = update
    namespace["fit"](trainer, Mock())
    assert updated_steps == list(range(201, 427))
    assert len(updated_steps) == 226
    trainer._shutdown_dump_executor.assert_called_once()
