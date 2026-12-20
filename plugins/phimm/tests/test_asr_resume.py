"""Exercise the production ASR resume method without the distributed runtime."""

import ast
import json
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
        node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == "_load_checkpoint"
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
        ),
    )
    trainer.actor_rollout_wg = Mock()
    trainer.train_dataloader = Mock()
    trainer.use_critic = False
    trainer.trainer_mode = "sync"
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
