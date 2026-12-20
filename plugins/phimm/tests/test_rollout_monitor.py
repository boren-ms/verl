"""Exercise the shared token-ID monitor and durable watchdog without a GPU runtime."""

import ast
import json
import runpy
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]


class Options(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


class Response(list):
    def tolist(self):
        return list(self)


def monitor_fixture(enabled=True, directory=None):
    path = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    definition = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    definition.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    definition.body = [
        node
        for node in definition.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_compute_metrics", "_monitor_training_responses", "_write_generations"}
    ]
    parent = type("Parent", (), {"_compute_metrics": Mock(), "_write_generations": Mock()})
    helper = runpy.run_path(str(ROOT / "plugins/phimm/src/recipe/phimm/agentic/loopguard.py"))
    namespace = {
        "Parent": parent,
        "Path": Path,
        "json": json,
        "defaultdict": defaultdict,
        "tq": Mock(),
        "upload_path": Mock(),
        "response_loop_metrics": helper["response_loop_metrics"],
        "_compute_reward_metrics": Mock(return_value={}),
    }
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[])), str(path), "exec"), namespace
    )
    trainer = namespace["ASRTrainerMixin"]()
    trainer.config = Options(
        asr=Options(
            rollout_monitor={"enable": enabled, "patience": 10, "max_capped_segments": 10},
            validation_remote_dir="az://account/validation",
            rollout_remote_dir="az://account/rollout",
        ),
        trainer=Options(save_freq=100, rollout_data_dir="rollout", validation_data_dir=directory),
    )
    trainer.total_training_steps = 426
    for name in ("_log_rollout_data", "_save_checkpoint", "_shutdown_dump_executor", "logger"):
        setattr(trainer, name, Mock())
    return trainer, namespace


def monitor_step(trainer, namespace, capped, step=1, padded=0):
    responses = [Response(range(768)) for _ in range(capped + padded)]
    responses.append(Response([1] * 20))
    namespace["tq"].kv_batch_get.return_value = {"responses": SimpleNamespace(unbind=lambda: responses)}
    batch = SimpleNamespace(
        keys=list(range(len(responses))),
        partition_id="train",
        tags=[{}] * capped + [{"is_padding": True}] * padded + [{}],
    )
    metrics = {}
    trainer._monitor_training_responses(batch, metrics, {}, step)
    return metrics


def test_disabled_monitor_does_not_read_responses():
    trainer, namespace = monitor_fixture(False)
    trainer._monitor_training_responses(None, {}, {}, 1)
    namespace["tq"].kv_batch_get.assert_not_called()


@pytest.mark.parametrize("save_freq", [-1, 100])
def test_diagnostic_watchdog_still_stops_but_never_saves(save_freq):
    trainer, namespace = monitor_fixture()
    trainer.config.asr.diagnostic_steps = 3
    trainer.config.asr.rollout_monitor["initial_cap_streak"] = 9
    trainer.config.trainer.save_freq = save_freq
    with pytest.raises(RuntimeError, match="watchdog stopped"):
        monitor_step(trainer, namespace, 11, step=27)
    trainer._save_checkpoint.assert_not_called()
    trainer.logger.log.assert_called_once()
    trainer._log_rollout_data.assert_called_once()
    trainer._shutdown_dump_executor.assert_called_once()


def test_monitor_uses_token_ids_and_excludes_padding():
    trainer, namespace = monitor_fixture()
    metrics = monitor_step(trainer, namespace, 10, padded=5)
    assert metrics["asr_rollout/cap768"] == 10
    assert metrics["asr_rollout/cap768_streak"] == 0
    assert metrics["asr_rollout/segments"] == 11
    assert metrics["asr_rollout/high_rep5"] == 1
    assert metrics["asr_rollout/rep5_mean"] == pytest.approx((1 - 1 / 16) / 11)
    trainer._save_checkpoint.assert_not_called()


@pytest.mark.parametrize("step,already_saved", [(10, False), (100, True), (426, True)])
def test_watchdog_logs_dumps_and_saves_last_step_before_stopping(step, already_saved):
    trainer, namespace = monitor_fixture()
    for count in range(9):
        metrics = monitor_step(trainer, namespace, 11, step=count + 1)
        assert metrics["asr_rollout/cap768_streak"] == count + 1
    with pytest.raises(RuntimeError, match="10 consecutive"):
        monitor_step(trainer, namespace, 11, step=step)
    logged = trainer.logger.log.call_args.kwargs
    assert logged["step"] == step
    assert logged["data"]["asr_rollout/watchdog_stop"] == 1
    assert logged["data"]["asr_rollout/cap768"] == 11
    assert trainer._save_checkpoint.call_count == int(not already_saved)
    trainer._log_rollout_data.assert_called_once()
    trainer._shutdown_dump_executor.assert_called_once()


def test_exactly_ten_capped_segments_resets_the_violation_streak():
    trainer, namespace = monitor_fixture()
    for _ in range(9):
        monitor_step(trainer, namespace, 11)
    assert monitor_step(trainer, namespace, 10)["asr_rollout/cap768_streak"] == 0
    assert monitor_step(trainer, namespace, 11)["asr_rollout/cap768_streak"] == 1


def test_resume_can_restore_the_logged_violation_streak():
    trainer, namespace = monitor_fixture()
    trainer.config.asr.rollout_monitor["initial_cap_streak"] = 9
    with pytest.raises(RuntimeError, match="10 consecutive"):
        monitor_step(trainer, namespace, 11, step=42)
    trainer._save_checkpoint.assert_called_once()


def test_production_metrics_path_invokes_monitor_after_reward_metrics():
    trainer, namespace = monitor_fixture()
    batch = SimpleNamespace(keys=["segment"], partition_id="train", tags=[{}])
    namespace["tq"].kv_batch_get.return_value = {"extra_fields": [{"reward_extra_info": {"wer": 1}}]}
    trainer._monitor_training_responses = Mock()
    metrics = {}
    trainer._compute_metrics(batch, metrics, {}, 10, 0)
    trainer._monitor_training_responses.assert_called_once_with(batch, metrics, {}, 10)


def test_training_dump_is_not_split_or_uploaded_as_validation(tmp_path):
    trainer, namespace = monitor_fixture(directory=str(tmp_path / "validation"))
    dump = tmp_path / "rollout"
    trainer._write_generations([], [], [], [], {}, str(dump), 10)
    namespace["upload_path"].assert_called_once_with(dump / "10.jsonl", "az://account/rollout/10.jsonl")


def test_validation_dump_keeps_per_source_artifacts(tmp_path):
    trainer, namespace = monitor_fixture(directory=str(tmp_path))
    (tmp_path / "10.jsonl").write_text(json.dumps({"asr_data_source": "e21", "output": "words"}) + "\n")
    trainer._write_generations([], [], [], [], {}, str(tmp_path), 10)
    assert json.loads((tmp_path / "e21/10.jsonl").read_text())["output"] == "words"
    assert namespace["upload_path"].call_count == 2
    assert all("/rollout/" not in call.args[1] for call in namespace["upload_path"].call_args_list)
