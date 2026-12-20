"""核对详细 dump 的 GSPO 分支、原始 token 对齐及默认关闭行为。"""

import ast
import runpy
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
record_response = runpy.run_path(str(ROOT / "plugins/phimm/src/recipe/phimm/agentic/rollout_dump.py"))[
    "detailed_response_record"
]


@pytest.mark.parametrize("method", ["_dump_generations", "_shutdown_dump_executor"])
def test_production_writer_failure_is_fail_closed(method):
    path = ROOT / "verl/trainer/ppo/v1/trainer_base.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == method
    )
    definition.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    failed = Future()
    failed.set_exception(OSError("injected disk or upload failure"))
    trainer = SimpleNamespace(
        global_steps=27,
        _dump_futures=[failed],
        _dump_executor=Mock(),
        _write_generations=Mock(),
    )
    trainer._dump_executor.submit.return_value = Future()
    arguments = [[], [], [], [], {}, "unused"] if method == "_dump_generations" else []
    with pytest.raises(OSError, match="injected disk or upload failure"):
        namespace[method](trainer, *arguments)


@pytest.mark.parametrize(
    "ratio,advantage,clipped",
    [(1.002, 1, True), (1.002, -1, False), (0.998, 1, False), (0.998, -1, True), (1, -1, False)],
)
def test_gspo_clip_branch_depends_on_advantage_sign(ratio, advantage, clipped):
    old = torch.tensor([-1.0, -2.0, -3.0])
    current = old + torch.tensor(ratio).log()
    record = record_response(
        torch.tensor([101, 102, 103]),
        torch.tensor([0, 1, 1]),
        current,
        old,
        old - 2,
        torch.full((3,), advantage),
        torch.ones(3),
        clip_low=0.0003,
        clip_high=0.0004,
        tis_cap=5,
    )
    assert record["clipped_branch"] is clipped
    assert record["clipped_branch_token_mask"] == [False, clipped, clipped]
    assert record["current_old_seq_ratio"] == pytest.approx(ratio)
    assert record["old_rollout_ratio_safety_clamped"] == pytest.approx([torch.exp(torch.tensor(2.0)).item()] * 3)
    assert record["tis_truncated_token_mask"] == [False, True, True]
    assert record["response_token_ids"] == [101, 102, 103]


def test_empty_mask_is_finite_and_never_classified_as_clipped():
    zeros = torch.zeros(3)
    record = record_response(
        torch.tensor([1, 2, 3]),
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        clip_low=0.0003,
        clip_high=0.0004,
        tis_cap=5,
    )
    assert record["current_old_seq_ratio"] == 1
    assert not record["clipped_branch"]
    assert record["trainable_tokens"] == 0


def test_token_alignment_mismatch_fails_instead_of_retokenizing():
    with pytest.raises(ValueError, match="align with original"):
        record_response(torch.tensor([1, 2]), *[torch.zeros(3)] * 6, clip_low=0.0003, clip_high=0.0004, tis_cap=5)


def production_worker_method(name, namespace):
    path = ROOT / "verl/workers/engine_workers.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    definition.decorator_list = []
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class WorkerData(dict):
    @property
    def shape(self):
        return (2,)


class Output(dict):
    def cpu(self):
        return self


def worker_namespace():
    return {
        "TensorDict": dict,
        "torch": torch,
        "maybe_fix_3d_position_ids": lambda data: None,
        "NonTensorData": lambda value: value,
        "Timer": lambda **kwargs: nullcontext(),
        "append_to_dict": lambda metrics, output: None,
        "tu": SimpleNamespace(
            pop=lambda data, key, default=None: data.pop(key, default),
            make_iterator=lambda data, **kwargs: iter([data]),
            assign_non_tensor=lambda data, **values: data.update(values),
            get=lambda data, key, default=None: data.get(key, default),
            get_tensordict=lambda tensor_dict, non_tensor_dict: Output({**tensor_dict, **non_tensor_dict}),
        ),
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_actual_worker_retains_exact_forward_only_when_enabled(enabled):
    namespace = worker_namespace()
    original = torch.nested.as_nested_tensor([torch.tensor([1.0, 2.0]), torch.tensor([3.0])], layout=torch.jagged)
    data = WorkerData(mini_batch_size=16, epochs=1, dump_actor_log_probs=enabled)
    worker = SimpleNamespace(
        engine=SimpleNamespace(
            get_data_parallel_size=lambda: 8,
            get_data_parallel_rank=lambda: 0,
            train_mode=lambda **kwargs: nullcontext(),
            is_mp_src_rank_with_outputs=lambda: True,
        ),
        profiler=Mock(),
        train_batch=Mock(return_value={"metrics": {}, "actor_update_log_probs": original}),
    )
    output = production_worker_method("train_mini_batch", namespace)(worker, data)
    assert output["metrics"]["mini_batch_updates"] == [1]
    assert worker.train_batch.call_count == 1
    assert data["update_lr_scheduler"] is True
    if enabled:
        assert output["actor_update_log_probs"] is original
        assert data["return_model_output"] is True
    else:
        assert "actor_update_log_probs" not in output
        assert "return_model_output" not in data


@pytest.mark.parametrize("overrides", [{"epochs": 2}, {"mini_batch_size": 8}, {"dataloader_kwargs": {"shuffle": True}}])
def test_dump_refuses_ambiguous_update_or_row_order(overrides):
    namespace = worker_namespace()
    data = WorkerData(mini_batch_size=16, epochs=1, dump_actor_log_probs=True)
    data.update(overrides)
    worker = SimpleNamespace(engine=SimpleNamespace(get_data_parallel_size=lambda: 8), train_batch=Mock())
    with pytest.raises(ValueError, match="one full-batch update"):
        production_worker_method("train_mini_batch", namespace)(worker, data)
    worker.train_batch.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_train_batch_preserves_production_logprobs_without_another_forward(enabled):
    namespace = worker_namespace()
    logits = object()
    model_output = {"log_probs": logits, "entropy": object()}
    forward = Mock(return_value={"model_output": model_output, "metrics": {}})

    class Timer:
        last = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    namespace["Timer"] = lambda **kwargs: Timer()
    worker = SimpleNamespace(
        loss_fn=object(),
        engine_config=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=True,
            max_token_len_per_gpu=20,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        model_config={},
        engine=SimpleNamespace(
            train_mode=lambda **kwargs: nullcontext(),
            train_batch=forward,
            is_mp_src_rank_with_outputs=lambda: True,
        ),
        _postprocess_output=Mock(side_effect=lambda output, **kwargs: Output(output)),
    )
    output = production_worker_method("train_batch", namespace)(worker, WorkerData(dump_actor_log_probs=enabled))
    assert forward.call_count == 1
    if enabled:
        assert output["model_output"] == {"actor_update_log_probs": logits}
    else:
        assert "model_output" not in output


def test_actor_metrics_survive_batched_transferqueue_collection():
    fixture = runpy.run_path(str(Path(__file__).with_name("test_actor_full_batch.py")))
    trainer, _ = fixture["trainer_fixture"]()
    batch = fixture["Batch"](16)
    collected = fixture["Batch"](16)
    collected.extra_info = {"metrics": [{"actor/mfu": 0.1, "mini_batch_updates": [1]}] * 8}
    trainer.actor_rollout_wg.update_actor.return_value = collected
    metrics = {}
    trainer._update_actor(batch, metrics)
    assert metrics == {"perf/mfu/actor": 0.1, "mini_batch_updates": [1]}


def test_production_dump_uses_exact_tokens_filters_padding_and_keeps_sort_order():
    root = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    definition = next(
        node
        for node in ast.walk(ast.parse(root.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "_log_rollout_data"
    )
    padding = ROOT / "verl/workers/utils/padding.py"
    extract = next(
        node
        for node in ast.parse(padding.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "response_from_nested"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[extract], type_ignores=[]), str(padding), "exec"), namespace)
    nested = lambda rows: torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)
    data = {
        "prompts": nested([[31], [32], [33]]),
        "responses": nested([[11, 12], [13], [14]]),
        "response_mask": nested([[0, 1], [1], [0]]),
        "actor_update_log_probs": nested([[-5.0, -2.0, -1.0, -9.0], [-5.0, -3.0, -9.0], [-5.0, -4.0, -9.0]]),
        "old_log_probs": nested([[-2.0, -1.0], [-3.0], [-4.0]]),
        "rollout_log_probs": nested([[-3.0, -2.0], [-4.0], [-5.0]]),
        "advantages": nested([[-1.0, -1.0], [1.0], [0.0]]),
        "rollout_is_weights": nested([[0.0, 2.0], [2.0], [0.0]]),
        "rm_scores": nested([[0.0, -2.0], [1.0], [0.0]]),
        "extra_fields": iter([{"asr_greedy_dump": {"text": "first"}}, {"asr_greedy_dump": {"text": "second"}}, {}]),
        "reward_model": iter([{"ground_truth": "ref-first"}, {"ground_truth": "ref-second"}, {}]),
    }
    namespace.update(tq=SimpleNamespace(kv_batch_get=lambda **kwargs: data), detailed_response_record=record_response)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(root), "exec"), namespace)
    fixture = runpy.run_path(str(Path(__file__).with_name("test_actor_full_batch.py")))
    config = fixture["Config"]
    trainer = SimpleNamespace(
        config=config(
            asr={"detailed_rollout_dump": True},
            actor_rollout_ref=config(
                actor=config(clip_ratio_low=0.0003, clip_ratio_high=0.0004),
                rollout=config(custom=config(no_repeat_ngram_size=15, no_repeat_ngram_window_size=512)),
            ),
            algorithm=config(
                rollout_correction=config(rollout_is="token", rollout_is_batch_normalize=False, rollout_is_threshold=5)
            ),
        ),
        tokenizer=SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens.tolist())),
        _dump_generations=Mock(),
    )
    batch = SimpleNamespace(keys=["u_1_0", "u_0_1", "u_9_0"], tags=[{}, {}, {"is_padding": True}], partition_id="train")
    namespace["_log_rollout_data"](trainer, batch, {}, "unused")
    written = trainer._dump_generations.call_args.kwargs
    assert written["gts"] == ["ref-second", "ref-first"]
    assert written["reward_extra_infos_dict"]["uid"] == ["u_0_1", "u_1_0"]
    records = written["reward_extra_infos_dict"]["diagnostics"]
    assert [record["response_token_ids"] for record in records] == [[13], [11, 12]]
    assert [record["current_log_probs"] for record in records] == [[-3.0], [-2.0, -1.0]]
    assert [record["greedy"]["text"] for record in records] == ["second", "first"]
    assert all(record["current_old_seq_ratio"] == 1 for record in records)
    assert all(all(changed is None for changed in record["no_repeat_ngram"]["token_changed"]) for record in records)
