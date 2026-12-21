"""Exercise production ASR batching hooks without Ray or GPU dependencies."""

import ast
import math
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
    def __init__(self, size):
        self.keys = list(range(size))
        self.tags = [{} for _ in self.keys]
        self.partition_id = "train"
        self.extra_info = {}

    def __len__(self):
        return len(self.keys)


def methods(path, class_name, names):
    definition = next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in names]


def trainer_fixture(enabled=True, mask=False):
    core = ROOT / "verl/trainer/ppo/v1/trainer_base.py"
    recipe = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    namespace = {
        "math": math,
        "KVBatchMeta": Batch,
        "tq": Mock(),
        "is_distillation_enabled": lambda config: False,
        "rename_dict": lambda metrics, prefix: metrics,
        "reduce_metrics": lambda metrics: metrics,
    }
    parent = ast.ClassDef(
        name="Parent",
        bases=[],
        keywords=[],
        body=methods(
            core,
            "PPOTrainer",
            {
                "_get_required_batch_multiple",
                "_get_actor_mini_batch_size",
                "_get_actor_loss_batch_size",
                "_update_actor",
            },
        ),
        decorator_list=[],
    )
    child = ast.ClassDef(
        name="Trainer",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=methods(
            recipe,
            "ASRTrainerMixin",
            {
                "_validate_full_batch_actor_update",
                "_get_required_batch_multiple",
                "_get_actor_mini_batch_size",
                "_get_actor_loss_batch_size",
                "_balance_batch",
                "_update_actor",
            },
        ),
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[parent, child], type_ignores=[]))
    exec(compile(module, str(recipe), "exec"), namespace)
    namespace["Parent"]._balance_batch = Mock(side_effect=lambda batch, *args, **kwargs: batch)
    trainer = namespace["Trainer"]()
    trainer.config = Config(
        asr={"full_batch_actor_update": enabled},
        opd={"mask_format_tokens": mask},
        actor_rollout_ref=Config(
            actor=Config(
                ppo_mini_batch_size=112,
                ppo_epochs=1,
                calculate_entropy=True,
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
    return trainer, namespace


@pytest.mark.parametrize("segments", [1, 80, 111, 112, 113, 170])
@pytest.mark.parametrize("dp_size", [7, 8, 32])
def test_full_batch_preserves_one_update_across_segment_counts(segments, dp_size):
    trainer, _ = trainer_fixture()
    multiple = trainer._get_required_batch_multiple(dp_size)
    assert multiple == dp_size
    size = math.ceil(segments * 16 / multiple) * multiple
    batch = Batch(size)
    batch.tags[segments * 16 :] = [{"is_padding": True} for _ in range(size - segments * 16)]
    trainer._update_actor(batch, {})
    assert batch.extra_info["mini_batch_size"] == size
    assert batch.extra_info["global_batch_size"] == segments * 16
    assert batch.extra_info["epochs"] == 1
    assert size // batch.extra_info["mini_batch_size"] == 1
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)


def test_default_batching_preserves_historical_two_update_case():
    trainer, _ = trainer_fixture(False)
    multiple = trainer._get_required_batch_multiple(8)
    assert multiple == 112 * 16
    batch = Batch(math.ceil(113 * 16 / multiple) * multiple)
    trainer._update_actor(batch, {})
    assert len(batch) // batch.extra_info["mini_batch_size"] == 2


def test_full_batch_rejects_all_padding_before_actor_dispatch():
    trainer, _ = trainer_fixture()
    batch = Batch(8)
    batch.tags = [{"is_padding": True} for _ in batch.keys]
    with pytest.raises(ValueError, match="non-padding samples"):
        trainer._update_actor(batch, {})
    trainer.actor_rollout_wg.update_actor.assert_not_called()


@pytest.mark.parametrize("dp_size", [7, 8, 32])
@pytest.mark.parametrize(
    "aggregation", ["seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm", "token-mean"]
)
def test_padding_preserves_global_loss_and_gradients(dp_size, aggregation):
    torch = pytest.importorskip("torch")
    import copy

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
    padding_functions = [
        node
        for node in ast.parse((ROOT / "verl/trainer/ppo/padding_utils.py").read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "construct_minimal_padding_template"
    ]
    namespace.update(
        copy=copy,
        build_padding_position_ids=lambda *args: torch.zeros(2),
        build_padding_routed_experts=lambda *args: None,
    )
    exec(compile(ast.Module(body=padding_functions, type_ignores=[]), "production_padding", "exec"), namespace)
    padding, tag = namespace["construct_minimal_padding_template"]({}, {}, 0)
    assert tag["is_padding"] and padding["loss_mask"].sum() == 0
    trainer, _ = trainer_fixture()
    size = math.ceil(16 / dp_size) * dp_size
    batch = Batch(size)
    batch.tags[16:] = [dict(tag) for _ in range(size - 16)]
    trainer._update_actor(batch, {})
    mask = torch.cat((torch.ones(16, 1), padding["loss_mask"].repeat(size - 16, 1)))
    baseline_values = torch.arange(1, 17, dtype=torch.float32).reshape(16, 1).requires_grad_()
    padded_values = torch.arange(1, size + 1, dtype=torch.float32).reshape(size, 1).requires_grad_()
    aggregate = namespace["agg_loss"]
    baseline = aggregate(baseline_values, torch.ones_like(baseline_values), aggregation)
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
    assert torch.allclose(padded_values.grad[:16], baseline_values.grad)
    assert torch.count_nonzero(padded_values.grad[16:]) == 0


@pytest.mark.parametrize("updates,epochs", [(1, 1), (2, 1), (2, 2)])
def test_worker_reports_executed_minibatch_updates(updates, epochs):
    torch = pytest.importorskip("torch")
    from contextlib import nullcontext

    definition = next(
        node
        for node in ast.walk(ast.parse((ROOT / "verl/workers/engine_workers.py").read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "train_mini_batch"
    )
    definition.decorator_list = []

    class Output(dict):
        def cpu(self):
            return self

    data = Config(shape=(updates * 2,), mini_batch_size=16, epochs=epochs)
    batches = [{} for _ in range(updates * epochs)]
    namespace = {
        "TensorDict": dict,
        "torch": torch,
        "maybe_fix_3d_position_ids": lambda data: None,
        "NonTensorData": lambda data: data,
        "Timer": lambda **kwargs: nullcontext(),
        "append_to_dict": lambda metrics, output: None,
        "tu": Config(
            pop=lambda data, key, default: data.__dict__.pop(key, default),
            make_iterator=Mock(return_value=batches),
            assign_non_tensor=lambda data, **values: data.update(values),
            get=lambda data, key: data[key],
            get_tensordict=lambda tensor_dict, non_tensor_dict: Output(non_tensor_dict),
        ),
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "production_worker", "exec"), namespace)
    worker = Config(
        engine=Config(
            get_data_parallel_size=lambda: 8,
            get_data_parallel_rank=lambda: 0,
            train_mode=lambda **kwargs: nullcontext(),
            is_mp_src_rank_with_outputs=lambda: True,
        ),
        profiler=Mock(),
        train_batch=Mock(return_value={"metrics": {}}),
    )
    result = namespace["train_mini_batch"](worker, data)
    assert worker.train_batch.call_count == updates * epochs
    assert worker.profiler.step.call_count == updates * epochs
    assert result["metrics"]["mini_batch_updates"] == [updates * epochs]
    assert [batch["update_lr_scheduler"] for batch in batches] == [False] * (updates * epochs - 1) + [True]


@pytest.mark.parametrize(
    "field,value", [("trainer_mode", "colocate_async"), ("use_critic", True), ("parameter_sync_step", 2)]
)
def test_full_batch_rejects_multiple_update_schedules(field, value):
    trainer, _ = trainer_fixture()
    setattr(trainer, field, value)
    with pytest.raises(ValueError, match="requires sync"):
        trainer._get_required_batch_multiple(8)


def test_full_batch_rejects_multiple_ppo_epochs_or_warmup():
    trainer, _ = trainer_fixture()
    trainer.config.actor_rollout_ref.actor.ppo_epochs = 2
    with pytest.raises(ValueError, match="ppo_epochs=1"):
        trainer._get_actor_mini_batch_size(Batch(16))
    trainer.config.actor_rollout_ref.actor.ppo_epochs = 1
    trainer.config.trainer.critic_warmup = 1
    with pytest.raises(ValueError, match="critic_warmup=0"):
        trainer._get_required_batch_multiple(8)


def test_default_mask_path_never_reads_transfer_queue():
    trainer, namespace = trainer_fixture(False)
    batch = Batch(16)
    assert trainer._balance_batch(batch, {}) is batch
    namespace["tq"].kv_batch_get.assert_not_called()


def test_segment_metrics_exclude_padding():
    trainer, _ = trainer_fixture()
    batch = Batch(48)
    batch.tags[32:] = [{"is_padding": True} for _ in range(16)]
    metrics = {}
    trainer._balance_batch(batch, metrics)
    assert metrics["asr/response_segments"] == 2


def test_header_only_global_batch_fails_before_loss_and_optimizer():
    torch = pytest.importorskip("torch")
    import runpy

    trainer, namespace = trainer_fixture(mask=True)
    helper = runpy.run_path(str(ROOT / "plugins/phimm/src/recipe/phimm/agentic/format_mask.py"))
    mask, _ = helper["training_response_mask"](
        {"opd": {"mask_format_tokens": True}}, Mock(decode=lambda *args, **kwargs: "<VERBATIM>"), [1], validate=False
    )
    namespace["tq"].kv_batch_get.return_value = {"response_mask": torch.tensor([mask])}
    with pytest.raises(ValueError, match="zero trainable tokens"):
        trainer._balance_batch(Batch(1), {})
    trainer.actor_rollout_wg.update_actor.assert_not_called()
    namespace["Parent"]._balance_batch.assert_not_called()


def test_partial_header_only_batch_has_finite_real_token_mean_loss():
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
    namespace_loss = {"torch": torch, "Optional": Optional}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "production_loss", "exec"), namespace_loss)
    namespace_loss["verl_F"] = SimpleNamespace(masked_sum=namespace_loss["masked_sum"])

    trainer, namespace = trainer_fixture(mask=True)
    masks = torch.tensor([[0, 0], [0, 1]])
    namespace["tq"].kv_batch_get.return_value = {"response_mask": masks}
    batch = Batch(2)
    assert trainer._balance_batch(batch, {}) is batch
    loss_mat = torch.tensor([[2.0, 3.0], [4.0, 5.0]], requires_grad=True)
    loss = namespace_loss["agg_loss"](loss_mat, masks, "token-mean")
    assert loss.item() == 5
    loss.backward()
    assert torch.equal(loss_mat.grad, masks)


@pytest.mark.parametrize("enabled", [False, True])
def test_header_mask_opts_into_worker_empty_minibatch_guard(enabled):
    trainer, _ = trainer_fixture(mask=enabled)
    batch = Batch(16)
    trainer._update_actor(batch, {})
    assert batch.extra_info.get("reject_empty_loss", False) is enabled


@pytest.mark.parametrize(
    "enabled,forward_only,has_body",
    [(True, False, False), (False, False, False), (True, True, False), (True, False, True)],
)
def test_fsdp_checks_global_not_local_empty_tokens(monkeypatch, enabled, forward_only, has_body):
    torch = pytest.importorskip("torch")
    from contextlib import nullcontext

    path = ROOT / "verl/workers/engine/fsdp/transformer_impl.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "forward_backward_batch"
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda count, **kwargs: count.add_(int(has_body)))
    namespace = {
        "torch": torch,
        "TensorDict": dict,
        "Callable": object,
        "get_device_id": lambda: "cpu",
        "tu": SimpleNamespace(
            assign_non_tensor=lambda data, **values: data.update(values),
            get_non_tensor_data=lambda data, key, default: data.get(key, default),
        ),
        "prepare_micro_batches": Mock(return_value=([], [])),
        "nullcontext": nullcontext,
        "postprocess_batch_func": Mock(return_value="completed"),
    }
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    engine = SimpleNamespace(
        ulysses_sequence_parallel_size=1, get_data_parallel_group=lambda: None, get_data_parallel_size=lambda: 8
    )
    data = {"loss_mask": torch.zeros((1, 1)), "reject_empty_loss": enabled}
    if enabled and not forward_only and not has_body:
        with pytest.raises(ValueError, match="global mini-batch"):
            namespace["forward_backward_batch"](engine, data, None, forward_only)
        namespace["prepare_micro_batches"].assert_not_called()
    else:
        assert namespace["forward_backward_batch"](engine, data, None, forward_only) == "completed"
