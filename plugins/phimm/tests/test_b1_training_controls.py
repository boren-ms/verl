"""在 CPU 上验证 B1/B2 可选控制、生产调度调用和看门狗边界。"""

import ast
import math
import runpy
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
CONTROLS = runpy.run_path(str(ROOT / "plugins/phimm/src/recipe/phimm/agentic/training_controls.py"))


def load_recipe(name):
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(ROOT / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
        return compose(
            config_name=f"v2611_dev/opd2b/{name}",
            overrides=[f"hydra.searchpath=[file://{ROOT / 'verl/trainer/config'}]"],
        )


def test_recipes_differ_only_in_cap_and_identity():
    baseline = load_recipe("rl_sc23_b1")
    control = load_recipe("rl_sc23_b2")
    assert baseline.asr.advantage_floor == -0.5 and control.asr.advantage_floor is None
    control.asr.advantage_floor = -0.5
    control.trainer.experiment_name = baseline.trainer.experiment_name
    assert OmegaConf.to_container(baseline, resolve=True) == OmegaConf.to_container(control, resolve=True)
    assert baseline.asr.context_aware.training_source == "none"
    assert baseline.asr.context_aware.validation_source == "generated"
    assert baseline.algorithm.adv_estimator == "remax"
    assert baseline.algorithm.get("adv_baseline_override") is None
    assert baseline.asr.full_batch_actor_update and baseline.opd.mask_format_tokens
    assert not baseline.actor_rollout_ref.model.lora.merge
    assert baseline.actor_rollout_ref.rollout.n == 16
    assert baseline.data.max_response_length == 768
    assert baseline.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert baseline.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    assert sum(source.sample for source in baseline.data.mix[0].datasource) == 27690 == 65 * 426
    assert baseline.trainer.total_training_steps == 426
    assert not baseline.asr.get("loopguard") and not baseline.asr.get("reset_dataloader_on_resume")


@pytest.mark.parametrize("floor", [0, 0.1, float("nan"), float("inf"), -float("inf"), True])
def test_invalid_floor_fails_closed(floor):
    with pytest.raises(ValueError, match="finite negative"):
        CONTROLS["validate_advantage_floor"](floor)


def test_cap_changes_only_valid_negative_advantages_and_records_actual_fraction():
    advantages = torch.tensor([[-2.0, -0.5, 0.0, 3.0, -9.0], [-4.0, 2.0, 0.0, 0.0, 0.0]])
    original = advantages.clone()
    response_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
    output, metrics = CONTROLS["transform_advantages"](advantages, response_mask, [False, True], floor=-0.5)
    torch.testing.assert_close(output, torch.tensor([[-0.5, -0.5, 0.0, 3.0, -9.0], [-4.0, 2.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(advantages, original)
    assert metrics["asr_adv/valid_tokens"] == 4
    assert metrics["asr_adv/clipped_fraction"] == 0.25
    assert metrics["asr_adv/before_positive_fraction"] == 0.25
    assert metrics["asr_adv/before_negative_fraction"] == 0.5
    assert metrics["asr_adv/before_zero_fraction"] == 0.25
    assert metrics["asr_adv/after_min"] == -0.5


def test_disabled_cap_is_identity_and_empty_masks_are_finite():
    advantages = torch.tensor([[-2.0, 4.0]])
    output, metrics = CONTROLS["transform_advantages"](advantages, torch.ones_like(advantages), [False])
    assert output is advantages and metrics["asr_adv/clipped_fraction"] == 0
    output, metrics = CONTROLS["transform_advantages"](advantages, torch.zeros_like(advantages), [False], floor=-0.5)
    torch.testing.assert_close(output, advantages)
    assert all(math.isfinite(value) for value in metrics.values())


def test_nonfinite_valid_advantage_is_not_hidden_by_cap():
    with pytest.raises(ValueError, match="Nonfinite"):
        CONTROLS["transform_advantages"](torch.tensor([[-float("inf")]]), torch.ones(1, 1), [False], floor=-0.5)


@pytest.fixture
def trainer_runtime():
    core_path = ROOT / "verl/trainer/ppo/v1/trainer_base.py"
    core = next(
        node
        for node in ast.parse(core_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer"
    )
    selected = {
        "_get_required_batch_multiple",
        "_get_actor_mini_batch_size",
        "_get_actor_loss_batch_size",
        "_postprocess_advantages",
        "_compute_advantage",
        "_update_actor",
    }
    core.body = [node for node in core.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    core.bases = []
    namespace = {
        "KVBatchMeta": object,
        "TensorDict": dict,
        "math": math,
        "is_distillation_enabled": lambda config: False,
        "rename_dict": lambda metrics, prefix: {prefix + key: value for key, value in metrics.items()},
        "reduce_metrics": lambda metrics: metrics,
        **CONTROLS,
    }
    exec(compile(ast.Module(body=[core], type_ignores=[]), str(core_path), "exec"), namespace)
    trainer_path = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    mixin = next(
        node
        for node in ast.parse(trainer_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    queue_get = Mock()
    namespace.update(tq=SimpleNamespace(kv_batch_get=queue_get), defaultdict=defaultdict)
    exec(compile(ast.Module(body=[mixin], type_ignores=[]), str(trainer_path), "exec"), namespace)
    trainer_type = type("TestTrainer", (namespace["ASRTrainerMixin"], namespace["PPOTrainer"]), {})
    trainer = trainer_type()
    trainer.config = load_recipe("rl_sc23_b1")
    trainer.trainer_mode = "sync"
    trainer.parameter_sync_step = 1
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer.total_training_steps = 426
    trainer.actor_rollout_wg = SimpleNamespace(update_actor=Mock(return_value={"metrics": {"mfu": 1.0}}))
    trainer.logger = Mock()
    trainer._save_checkpoint = Mock()
    trainer._shutdown_dump_executor = Mock()
    trainer._log_rollout_data = Mock()
    return trainer, queue_get


class Batch:
    def __init__(self, real_rows, padded_rows=0):
        self.tags = [{} for _ in range(real_rows)] + [{"is_padding": True} for _ in range(padded_rows)]
        self.keys = list(range(len(self.tags)))
        self.partition_id = "train"
        self.extra_info = {}

    def __len__(self):
        return len(self.tags)


@pytest.mark.parametrize("real_rows,padded_rows", [(1792, 0), (1800, 0), (1793, 7)])
def test_full_batch_production_update_is_once_and_uses_real_denominator(trainer_runtime, real_rows, padded_rows):
    trainer, _ = trainer_runtime
    batch = Batch(real_rows, padded_rows)
    trainer._update_actor(batch, {})
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)
    assert batch.extra_info["mini_batch_size"] == len(batch)
    assert batch.extra_info["global_batch_size"] == real_rows
    assert batch.extra_info["epochs"] == 1
    assert trainer._get_required_batch_multiple(8) == 8


def test_disabled_full_batch_uses_original_sizes(trainer_runtime):
    trainer, _ = trainer_runtime
    trainer.config.asr.full_batch_actor_update = False
    batch = Batch(1800)
    trainer._update_actor(batch, {})
    assert batch.extra_info["mini_batch_size"] == batch.extra_info["global_batch_size"] == 65 * 16
    assert trainer._get_required_batch_multiple(8) == 65 * 16


@pytest.mark.parametrize("change", ["async", "critic", "epochs", "sync_step", "warmup"])
def test_full_batch_rejects_multiple_updates_or_incompatible_mode(trainer_runtime, change):
    trainer, _ = trainer_runtime
    if change == "async":
        trainer.trainer_mode = "async"
    elif change == "critic":
        trainer.use_critic = True
    elif change == "epochs":
        trainer.config.actor_rollout_ref.actor.ppo_epochs = 2
    elif change == "sync_step":
        trainer.parameter_sync_step = 2
    else:
        trainer.config.trainer.critic_warmup = 1
    with pytest.raises(ValueError, match="ASR full-batch"):
        trainer._get_actor_mini_batch_size(Batch(8))


def test_cap_postprocess_keeps_returns_rewards_and_greedy_baseline(trainer_runtime):
    trainer, _ = trainer_runtime
    fields = {"advantages": torch.tensor([[-1.0, 2.0]]), "response_mask": torch.ones(1, 2)}
    for field in ("returns", "rm_scores", "reward_baselines"):
        fields[field] = torch.tensor([[7.0, 8.0]])
    snapshots = {field: value.clone() for field, value in fields.items()}
    metrics = {}
    trainer._postprocess_advantages(SimpleNamespace(batch=fields), Batch(1), metrics)
    torch.testing.assert_close(fields["advantages"], torch.tensor([[-0.5, 2.0]]))
    for field in ("returns", "rm_scores", "reward_baselines", "response_mask"):
        torch.testing.assert_close(fields[field], snapshots[field])
    assert metrics["asr_adv/clipped_fraction"] == 0.5


@pytest.mark.parametrize("count,expected", [(767, False), (768, True), (769, True)])
def test_cap_detection_uses_full_response_not_loss_mask(count, expected):
    assert CONTROLS["response_loop_metrics"](list(range(count)))["hit_token_cap"] is expected
    assert CONTROLS["response_loop_metrics"]([1] * 30)["high_repetition"]
    assert not CONTROLS["response_loop_metrics"]([1] * 4)["high_repetition"]


def responses(queue_get, capped, padding=0):
    rows = [torch.arange(768) for _ in range(capped)] + [torch.arange(767)]
    rows += [torch.arange(768) for _ in range(padding)]
    queue_get.return_value = {"responses": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    return Batch(capped + 1, padding)


def test_watchdog_default_off_does_not_read_queue(trainer_runtime):
    trainer, queue_get = trainer_runtime
    trainer.config.asr.rollout_monitor.enable = False
    trainer._monitor_training_responses(Batch(1), {}, {}, 1)
    queue_get.assert_not_called()


def test_watchdog_threshold_reset_padding_and_tenth_violation(trainer_runtime):
    trainer, queue_get = trainer_runtime
    batch = responses(queue_get, 10, padding=2)
    metrics = {}
    trainer._monitor_training_responses(batch, metrics, {}, 1)
    assert metrics["asr_rollout/cap768"] == 10
    assert metrics["asr_rollout/segments"] == 11
    assert metrics["asr_rollout/cap768_streak"] == 0
    batch = responses(queue_get, 11)
    for step in range(2, 6):
        trainer._monitor_training_responses(batch, {}, {}, step)
    batch = responses(queue_get, 10)
    trainer._monitor_training_responses(batch, {}, {}, 6)
    assert trainer._cap768_streak == 0
    batch = responses(queue_get, 11)
    for step in range(7, 16):
        trainer._monitor_training_responses(batch, {}, {}, step)
    trainer._save_checkpoint.assert_not_called()
    with pytest.raises(RuntimeError, match="10 consecutive"):
        trainer._monitor_training_responses(batch, {}, {}, 16)
    trainer._save_checkpoint.assert_called_once()
    trainer._log_rollout_data.assert_called_once()
    trainer._shutdown_dump_executor.assert_called_once()
    assert trainer.logger.log.call_args.kwargs["data"]["asr_rollout/watchdog_stop"] == 1


def test_watchdog_does_not_duplicate_scheduled_checkpoint(trainer_runtime):
    trainer, queue_get = trainer_runtime
    trainer._cap768_streak = 9
    with pytest.raises(RuntimeError):
        trainer._monitor_training_responses(responses(queue_get, 11), {}, {}, 100)
    trainer._save_checkpoint.assert_not_called()


def test_mask_rejects_all_header_batch_before_actor_update(trainer_runtime):
    trainer, queue_get = trainer_runtime
    queue_get.return_value = {"response_mask": torch.nested.as_nested_tensor([torch.zeros(3)], layout=torch.jagged)}
    with pytest.raises(ValueError, match="zero trainable"):
        trainer._balance_batch(Batch(1), {})
    trainer.actor_rollout_wg.update_actor.assert_not_called()


@pytest.mark.parametrize("floor,expected_negative", [(-0.5, -0.5), (None, -1.5)])
def test_real_greedy_advantage_to_nested_queue_publication(trainer_runtime, floor, expected_negative):
    import numpy as np
    from tensordict import TensorDict

    from verl import DataProto
    from verl.trainer.ppo import core_algos
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
    from verl.workers.utils.padding import response_to_nested

    trainer, queue_get = trainer_runtime
    trainer.config.asr.advantage_floor = floor
    trainer.config.algorithm.rollout_correction = None
    batch = Batch(2)
    batch.keys = ["parent_0_0", "parent_1_0"]
    masks = torch.nested.as_nested_tensor([torch.tensor([0, 1, 1]), torch.tensor([1, 1])], layout=torch.jagged)
    rewards = torch.nested.as_nested_tensor(
        [torch.tensor([0.0, 0.0, -0.5]), torch.tensor([0.0, 0.5])], layout=torch.jagged
    )
    queue_data = TensorDict(
        {
            "uid": torch.tensor([1, 1]),
            "response_mask": masks,
            "rm_scores": rewards,
            "reward_baselines": torch.tensor([1.0, -1.0]),
        },
        batch_size=2,
    )
    queue_get.return_value = queue_data
    queue_put = Mock(return_value=batch)
    trainer._compute_advantage.__func__.__globals__.update(
        np=np,
        DataProto=DataProto,
        TensorDict=TensorDict,
        core_algos=core_algos,
        compute_advantage_for_multi_trajectories=compute_advantage_for_multi_trajectories,
        response_to_nested=response_to_nested,
    )
    trainer._compute_advantage.__func__.__globals__["tq"].kv_batch_put = queue_put
    metrics = {}
    assert trainer._compute_advantage(batch, metrics) is batch
    queue_put.assert_called_once()
    published = queue_put.call_args.kwargs["fields"]
    torch.testing.assert_close(
        published["advantages"].unbind()[0], torch.tensor([-0.5, expected_negative, expected_negative])
    )
    torch.testing.assert_close(published["advantages"].unbind()[1], torch.tensor([1.5, 1.5]))
    torch.testing.assert_close(published["returns"].unbind()[0], torch.tensor([-0.5, -0.5, -0.5]))
    assert metrics["asr_adv/clipped_fraction"] == (0.5 if floor is not None else 0)
    torch.testing.assert_close(queue_data["reward_baselines"], torch.tensor([1.0, -1.0]))
