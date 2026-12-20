"""Exercise the PR #49 full-batch backport without Ray or GPU dependencies."""

import ast
import copy
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]


class Config(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


class Batch:
    def __init__(self, real_count, padded_count):
        self.keys = list(range(padded_count))
        self.partition_id = "test"
        self.tags = [{} for _ in range(real_count)] + [{"is_padding": True} for _ in range(padded_count - real_count)]
        self.extra_info = {}

    def __len__(self):
        return len(self.keys)


def methods(path, class_name, names):
    definition = next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in names]


def trainer_fixture(enabled=True):
    names = {
        "_get_required_batch_multiple",
        "_get_actor_mini_batch_size",
        "_get_actor_loss_batch_size",
        "_update_actor",
    }
    parent = ast.ClassDef(
        name="Parent",
        bases=[],
        keywords=[],
        body=methods(ROOT / "verl/trainer/ppo/v1/trainer_base.py", "PPOTrainer", names),
        decorator_list=[],
    )
    child = ast.ClassDef(
        name="Trainer",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=methods(
            ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py",
            "ASRTrainerMixin",
            names | {"_validate_full_batch_actor_update", "_balance_batch"},
        ),
        decorator_list=[],
    )
    namespace = {
        "math": math,
        "KVBatchMeta": Batch,
        "is_distillation_enabled": lambda config: False,
        "rename_dict": lambda metrics, prefix: metrics,
        "reduce_metrics": lambda metrics: metrics,
        "tq": Config(kv_batch_get=Mock()),
    }
    module = ast.fix_missing_locations(ast.Module(body=[parent, child], type_ignores=[]))
    exec(compile(module, "production_trainer", "exec"), namespace)
    namespace["Parent"]._balance_batch = Mock(side_effect=lambda batch, *args, **kwargs: batch)
    trainer = namespace["Trainer"]()
    trainer.config = Config(
        asr={"full_batch_actor_update": enabled},
        actor_rollout_ref=Config(
            actor=Config(
                ppo_mini_batch_size=65,
                ppo_epochs=1,
                calculate_entropy=False,
                entropy_coeff=0,
                data_loader_seed=42,
                shuffle=False,
            ),
            rollout=Config(n=16, temperature=1.0),
        ),
        trainer=Config(critic_warmup=0),
    )
    trainer.use_critic = False
    trainer.parameter_sync_step = 1
    trainer.trainer_mode = "sync"
    trainer.global_steps = 1
    trainer.actor_rollout_wg = Mock()
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"actor/mfu": 0}}
    trainer.test_namespace = namespace
    return trainer


@pytest.mark.parametrize("segments", [1, 92, 112, 131])
@pytest.mark.parametrize("dp_size", [7, 8, 32])
def test_full_batch_dispatches_once_with_real_sample_denominator(segments, dp_size):
    trainer = trainer_fixture()
    assert trainer._get_required_batch_multiple(dp_size) == dp_size
    real_count = segments * 16
    padded_count = math.ceil(real_count / dp_size) * dp_size
    batch = Batch(real_count, padded_count)
    trainer._update_actor(batch, {})
    assert batch.extra_info["mini_batch_size"] == padded_count
    assert batch.extra_info["global_batch_size"] == real_count
    assert batch.extra_info["epochs"] == 1
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)


@pytest.mark.parametrize("dp_size", [7, 8, 32])
@pytest.mark.parametrize("real_count", [16, 92 * 16])
@pytest.mark.parametrize(
    "aggregation", ["seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm", "token-mean"]
)
def test_padding_preserves_loss_and_real_gradients(dp_size, real_count, aggregation):
    torch = pytest.importorskip("torch")
    functions = []
    for path, name in [
        ("verl/utils/torch_functional.py", "masked_sum"),
        ("verl/trainer/ppo/core_algos.py", "agg_loss"),
    ]:
        functions.append(
            next(
                node
                for node in ast.parse((ROOT / path).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name
            )
        )
    namespace = {"torch": torch, "Optional": Optional}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "production_loss", "exec"), namespace)
    namespace["verl_F"] = SimpleNamespace(masked_sum=namespace["masked_sum"])
    padding_definition = next(
        node
        for node in ast.parse((ROOT / "verl/trainer/ppo/padding_utils.py").read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "construct_minimal_padding_template"
    )
    namespace.update(
        copy=copy,
        build_padding_position_ids=lambda *args: torch.zeros(2),
        build_padding_routed_experts=lambda *args: None,
    )
    exec(compile(ast.Module(body=[padding_definition], type_ignores=[]), "production_padding", "exec"), namespace)
    padding, tag = namespace["construct_minimal_padding_template"]({}, {}, 0)
    assert tag["is_padding"] and padding["loss_mask"].sum() == 0
    aggregate = namespace["agg_loss"]
    trainer = trainer_fixture()
    padded_count = math.ceil((real_count + 1) / dp_size) * dp_size
    batch = Batch(real_count, padded_count)
    batch.tags[real_count:] = [dict(tag) for _ in range(padded_count - real_count)]
    trainer._update_actor(batch, {})
    generator = torch.Generator().manual_seed(42)
    real_mask = (torch.arange(5).unsqueeze(0) < (torch.arange(real_count) % 6).unsqueeze(1)).float()
    mask = torch.cat((real_mask, torch.zeros(padded_count - real_count, 5)))
    baseline_values = torch.randn(real_count, 5, generator=generator, requires_grad=True)
    padded_values = torch.cat((baseline_values.detach(), torch.randn(padded_count - real_count, 5))).requires_grad_()
    baseline = aggregate(baseline_values, real_mask, aggregation, global_batch_size=real_count)
    rank_losses = [
        aggregate(
            values,
            local_mask,
            aggregation,
            dp_size=dp_size,
            batch_num_tokens=mask.sum(),
            global_batch_size=batch.extra_info["global_batch_size"],
        )
        for values, local_mask in zip(padded_values.chunk(dp_size), mask.chunk(dp_size), strict=True)
    ]
    reduced = torch.stack(rank_losses).mean()
    assert torch.allclose(reduced, baseline)
    baseline.backward()
    reduced.backward()
    assert torch.allclose(padded_values.grad[:real_count], baseline_values.grad)
    assert torch.count_nonzero(padded_values.grad[real_count:]) == 0
    if dp_size > real_count:
        assert any(not local_mask.any() for local_mask in mask.chunk(dp_size))


@pytest.mark.parametrize("segments,dp_size", [(92, 8), (112, 7), (131, 32)])
@pytest.mark.parametrize("steps", [1, 426])
def test_production_worker_executes_once_and_steps_scheduler_last(segments, dp_size, steps):
    torch = pytest.importorskip("torch")
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorData

    from verl.utils import tensordict_utils as tu

    trainer = trainer_fixture()
    real_count = segments * 16
    padded_count = math.ceil(real_count / dp_size) * dp_size
    batch = Batch(real_count, padded_count)
    trainer._update_actor(batch, {})
    definition = next(
        node
        for node in ast.walk(ast.parse((ROOT / "verl/workers/engine_workers.py").read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "train_mini_batch"
    )
    definition.decorator_list = []

    namespace = {
        "TensorDict": TensorDict,
        "torch": torch,
        "maybe_fix_3d_position_ids": lambda data: None,
        "NonTensorData": NonTensorData,
        "Timer": lambda **kwargs: nullcontext(),
        "append_to_dict": lambda metrics, output: None,
        "tu": tu,
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "production_worker", "exec"), namespace)
    scheduler_flags = []

    def train_batch(data):
        scheduler_flags.append(tu.get_non_tensor_data(data, "update_lr_scheduler", None))
        assert tu.get_non_tensor_data(data, "global_batch_size", None) == real_count
        return tu.get_tensordict({}, {"metrics": {}})

    worker = Config(
        engine=Config(
            get_data_parallel_size=lambda: dp_size,
            get_data_parallel_rank=lambda: 0,
            train_mode=lambda **kwargs: nullcontext(),
            is_mp_src_rank_with_outputs=lambda: True,
        ),
        profiler=Mock(),
        train_batch=Mock(side_effect=train_batch),
    )
    for _ in range(steps):
        local_count = padded_count // dp_size
        data = TensorDict({"sample": torch.zeros(local_count, 1)}, batch_size=[local_count])
        tu.assign_non_tensor(data, **batch.extra_info)
        namespace["train_mini_batch"](worker, data)
    assert worker.train_batch.call_count == worker.profiler.step.call_count == steps
    assert scheduler_flags == [True] * steps


def test_default_preserves_legacy_padding_and_partitioning():
    trainer = trainer_fixture(False)
    multiple = trainer._get_required_batch_multiple(8)
    assert multiple == 65 * 16
    batch = Batch(92 * 16, 2 * multiple)
    trainer._update_actor(batch, {})
    assert batch.extra_info["mini_batch_size"] == batch.extra_info["global_batch_size"] == 65 * 16
    assert len(batch) // batch.extra_info["mini_batch_size"] == 2


@pytest.mark.parametrize("real_count,padded_count", [(0, 0), (0, 8)])
def test_empty_or_all_padding_batch_is_rejected(real_count, padded_count):
    trainer = trainer_fixture()
    with pytest.raises(ValueError, match="requires"):
        trainer._update_actor(Batch(real_count, padded_count), {})
    trainer.actor_rollout_wg.update_actor.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("has_body", [False, True])
def test_full_batch_rejects_globally_empty_real_response_masks(enabled, has_body):
    torch = pytest.importorskip("torch")
    trainer = trainer_fixture(enabled)
    masks = torch.zeros(8, 3)
    masks[0, 0] = int(has_body)
    masks[1:] = 1
    batch = Batch(1, 8)
    trainer.test_namespace["tq"].kv_batch_get.return_value = {"response_mask": masks}
    if enabled and not has_body:
        with pytest.raises(ValueError, match="zero trainable tokens"):
            trainer._balance_batch(batch, {})
        trainer.test_namespace["Parent"]._balance_batch.assert_not_called()
        trainer.actor_rollout_wg.update_actor.assert_not_called()
    else:
        assert trainer._balance_batch(batch, {}) is batch
        if not enabled:
            trainer.test_namespace["tq"].kv_batch_get.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_full_batch_opts_into_global_worker_empty_loss_guard(enabled):
    trainer = trainer_fixture(enabled)
    batch = Batch(16, 16)
    trainer._update_actor(batch, {})
    assert batch.extra_info.get("reject_empty_loss", False) is enabled


@pytest.mark.parametrize(
    "enabled,forward_only,global_has_body",
    [(True, False, False), (False, False, False), (True, True, False), (True, False, True)],
)
def test_fsdp_allows_padding_only_rank_but_rejects_global_empty_loss(
    monkeypatch, enabled, forward_only, global_has_body
):
    torch = pytest.importorskip("torch")
    path = ROOT / "verl/workers/engine/fsdp/transformer_impl.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "forward_backward_batch"
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda count, **kwargs: count.add_(int(global_has_body)))
    namespace = {
        "torch": torch,
        "TensorDict": dict,
        "Callable": object,
        "get_device_id": lambda: "cpu",
        "tu": Config(
            assign_non_tensor=lambda data, **values: data.update(values),
            get_non_tensor_data=lambda data, key, default: data.get(key, default),
        ),
        "prepare_micro_batches": Mock(return_value=([], [])),
        "nullcontext": nullcontext,
        "postprocess_batch_func": Mock(return_value="completed"),
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    engine = Config(
        ulysses_sequence_parallel_size=1, get_data_parallel_group=lambda: None, get_data_parallel_size=lambda: 32
    )
    data = {"loss_mask": torch.zeros(1, 3), "reject_empty_loss": enabled}
    if enabled and not forward_only and not global_has_body:
        with pytest.raises(ValueError, match="global mini-batch"):
            namespace["forward_backward_batch"](engine, data, None, forward_only)
        namespace["prepare_micro_batches"].assert_not_called()
    else:
        assert namespace["forward_backward_batch"](engine, data, None, forward_only) == "completed"
        assert data["batch_num_tokens"] == int(global_has_body)


def test_production_fit_consumes_one_epoch_and_dispatches_exactly_426_updates():
    torch = pytest.importorskip("torch")
    trainer = trainer_fixture()
    trainer.actor_rollout_wg.update_actor.side_effect = lambda batch: {"metrics": {"actor/mfu": 0}}
    loader = torch.utils.data.DataLoader(range(27690), batch_size=65, drop_last=True, shuffle=False)
    trainer.steps_per_epoch = len(loader)
    trainer.total_training_steps = 426
    trainer.global_steps = 0
    trainer.config.trainer = Config(
        total_epochs=1,
        project_name="test",
        experiment_name="full_batch",
        logger=[],
        save_freq=100,
        test_freq=100,
        val_before_train=False,
        critic_warmup=0,
    )
    trainer.config.global_profiler = Config(steps=None)
    definition = next(
        node
        for node in ast.walk(ast.parse((ROOT / "verl/trainer/ppo/v1/trainer_base.py").read_text()))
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
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "production_fit", "exec"), namespace)
    for name in (
        "_reissue_inflight_prompts",
        "on_train_begin",
        "on_step_begin",
        "_start_profiling",
        "_stop_profiling",
        "on_step_end",
        "on_validate_begin",
        "on_validate_end",
        "_compute_metrics",
        "_shutdown_dump_executor",
        "on_train_end",
    ):
        setattr(trainer, name, Mock())
    trainer._consume_sync_metrics = Mock(return_value={})
    saved_steps = []
    validation_steps = []
    trainer._save_checkpoint = lambda: saved_steps.append(trainer.global_steps)
    trainer._validate = lambda: validation_steps.append(trainer.global_steps) or {"test_metric": 1}
    iterator = iter(loader)
    updated_steps = []
    consumed_rows = []

    def update(metrics, timing):
        consumed_rows.extend(next(iterator).tolist())
        segments = 92 + trainer.global_steps % 40
        batch = Batch(segments * 16, math.ceil(segments * 16 / 7) * 7)
        trainer._update_actor(batch, metrics)
        updated_steps.append(trainer.global_steps)
        return batch

    trainer.step = update
    namespace["fit"](trainer, Mock())
    assert updated_steps == list(range(1, 427))
    assert consumed_rows == list(range(27690))
    with pytest.raises(StopIteration):
        next(iterator)
    assert trainer.actor_rollout_wg.update_actor.call_count == 426
    assert saved_steps == validation_steps == [100, 200, 300, 400, 426]
    trainer._shutdown_dump_executor.assert_called_once()
    trainer.on_train_end.assert_not_called()


@pytest.mark.parametrize(
    "field,value", [("trainer_mode", "colocate_async"), ("use_critic", True), ("parameter_sync_step", 2)]
)
def test_full_batch_rejects_multiple_update_schedules(field, value):
    trainer = trainer_fixture()
    setattr(trainer, field, value)
    with pytest.raises(ValueError, match="requires sync"):
        trainer._get_required_batch_multiple(8)


def test_full_batch_rejects_multiple_epochs_and_critic_warmup():
    trainer = trainer_fixture()
    trainer.config.actor_rollout_ref.actor.ppo_epochs = 2
    with pytest.raises(ValueError, match="ppo_epochs=1"):
        trainer._get_required_batch_multiple(8)
    trainer.config.actor_rollout_ref.actor.ppo_epochs = 1
    trainer.config.trainer.critic_warmup = 1
    with pytest.raises(ValueError, match="critic_warmup=0"):
        trainer._get_required_batch_multiple(8)


def test_f5_only_changes_data_and_full_batch_configuration():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    directory = ROOT / "plugins/phimm/src/recipe/phimm/config/v2611_dev/opd2b"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        original = compose(config_name="opd")
        f5 = compose(config_name="opd_sc23_f5")
    assert original.asr.full_batch_actor_update is False
    assert f5.asr.full_batch_actor_update is True
    assert "reset_dataloader_on_resume" not in f5.asr
    assert f5.opd == original.opd
    assert f5.actor_rollout_ref.model == original.actor_rollout_ref.model
    assert f5.distillation == original.distillation
    assert f5.algorithm == original.algorithm
    assert f5.rewards == original.rewards
    assert f5.asr.context_aware == original.asr.context_aware
    assert f5.data.train_batch_size == f5.data.gen_batch_size == f5.actor_rollout_ref.actor.ppo_mini_batch_size == 65
    assert f5.trainer.total_epochs == 1
    assert f5.trainer.total_training_steps == f5.asr.expected_training_steps == 426
    assert f5.asr.expected_training_rows == 65 * 426
    assert [(entry.name, entry.sample) for entry in f5.data.mix[0].datasource] == [
        ("earnings_org", 6111),
        ("earnings_sc23", 5524),
        ("fisher_org", 5877),
        ("fisher_sc23", 5877),
        ("quartr_b2_1st74_org", 2175),
        ("quartr_b2_1st74_sc23", 2126),
    ]
    actor = OmegaConf.to_container(f5.actor_rollout_ref.actor, resolve=True)
    original_actor = OmegaConf.to_container(original.actor_rollout_ref.actor, resolve=True)
    actor.pop("ppo_mini_batch_size")
    original_actor.pop("ppo_mini_batch_size")
    assert actor == original_actor
