# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ruff: noqa: F811
"""Exercise default ReMax concurrency, terminal statuses and a test-only serial reference."""

import ast
import asyncio
import copy
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401

N = 3


def make_worker(loop, monkeypatch):
    worker_cls = loop.run.__globals__["ASRWorker"]
    base = worker_cls.__mro__[1]
    queue = SimpleNamespace(async_kv_put=AsyncMock())
    monkeypatch.setitem(sys.modules, "transfer_queue", queue)
    # Execute the real TQ spawning/settlement code without importing the GPU runtime.
    source = Path(__file__).parents[3] / "verl/trainer/ppo/v1/agent_loop_tq.py"
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AgentLoopWorkerTQBase")
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_prompt")
    settle = next(
        node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_settle_session_tasks"
    )
    namespace = {"asyncio": asyncio, "tq": queue, "logger": logging.getLogger(__name__), "Any": Any}
    exec(compile(ast.Module(body=[settle, method], type_ignores=[]), str(source), "exec"), namespace)
    monkeypatch.setattr(base, "_run_prompt", namespace["_run_prompt"], raising=False)

    async def base_run_agent_loop(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        self.traces.append((agent_name, trace))
        output = await self.sample_agent.run(sampling_params, **kwargs)
        return await self._agent_loop_postprocess(output, trajectory["validate"], **kwargs)

    records = []

    async def postprocess(self, output, validate, **kwargs):
        records.append((output, kwargs))

    monkeypatch.setattr(base, "_run_agent_loop", base_run_agent_loop, raising=False)
    monkeypatch.setattr(base, "_agent_loop_postprocess", postprocess, raising=False)
    worker = worker_cls()
    worker.config = OmegaConf.merge(
        loop.config,
        {"algorithm": {"adv_estimator": "remax"}, "actor_rollout_ref": {"rollout": {"n": N, "val_kwargs": {"n": N}}}},
    )
    loop.config = worker.config
    worker.make_agent = lambda: loop
    worker.sample_agent = loop
    worker.traces = []
    return worker, records, queue


def scorer(calls):
    def score(config, row, texts, extra_info=None):
        greedy = (extra_info or {}).get("greedy_reward")
        calls.append(copy.deepcopy(greedy))
        # Distinguish whole-chain replacements, including interactions between segments.
        values = [int(text.split("-")[-1]) / 1000 for text in texts]
        return {"score": sum(values) + (values[0] * values[-1] if len(values) > 1 else 0)}

    return score


def parent(rows):
    return {
        **rows[0],
        "asr_segments": rows,
        "asr_validate": False,
        "agent_name": "asr",
        "reward_model": {"ground_truth": "reference-0\nreference-1"},
        "extra_info": {"source": "keep"},
        "uid": "parent",
        "global_steps": 1,
    }


async def serial_reference(worker, prompt, sampling_params, trajectory, trace=False):
    # Only tests retain the previous ordering; production has no serial ReMax branch.
    prompt = {**prompt, **(await worker._greedy_fields(prompt))}
    return await worker.__class__.__mro__[1]._run_prompt(worker, prompt, sampling_params, trajectory, trace)


def run(loop, rows, monkeypatch, serial=False, trace=False, generate=None):
    loop.server_manager.generate.reset_mock()
    if generate is not None:
        loop.server_manager.generate.side_effect = generate
    worker, records, queue = make_worker(loop, monkeypatch)
    calls = []
    monkeypatch.setitem(loop.run.__globals__, "score_response", scorer(calls))
    method = serial_reference if serial else type(worker)._run_prompt
    asyncio.run(method(worker, parent(rows), {"logprobs": True}, {"validate": False}, trace))
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}
    assert worker.traces == [("asr", trace)] * N
    assert not getattr(worker, "_greedy_tasks", {})
    return records, calls


def summary(value):
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), value.tolist())
    if isinstance(value, SimpleNamespace):
        return summary(vars(value))
    if isinstance(value, dict):
        return {key: summary(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [summary(item) for item in value]
    return value


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("context_enabled", [False, True])
@pytest.mark.parametrize("segment_cf", [False, True])
def test_default_concurrency_matches_serial_every_field(
    multi_turn_loop, monkeypatch, context_enabled, segment_cf, trace
):
    from recipe.phimm.agentic import segment_cf as cf

    loop, rows, generated = multi_turn_loop
    loop.config.asr = {
        "context_aware": {"enable": context_enabled},
        "segment_cf": {"enable": segment_cf, "alpha": 0.35, "beta": 0.7},
    }
    loop.rollout_config.prompt_length = 512
    # Counterfactual timing is observational; freeze only that module clock for fieldwise equality.
    monkeypatch.setattr(cf, "time", SimpleNamespace(perf_counter=lambda: 0.0))

    async def generate(**kwargs):
        params = kwargs["sampling_params"]
        params.pop("max_tokens")
        index = 0 if kwargs["audio_data"][0][0] == 16 else 1
        tokens = [700 + index, 101] if params.get("temperature") == 0 else generated[index]
        return SimpleNamespace(token_ids=tokens, log_probs=[-0.1] * len(tokens), extra_fields={})

    serial, serial_calls = run(loop, rows, monkeypatch, serial=True, trace=trace, generate=generate)
    concurrent, concurrent_calls = run(loop, rows, monkeypatch, trace=trace, generate=generate)
    assert len(serial) == len(concurrent) == N
    key = lambda record: record[1]["session_id"]
    assert summary(sorted(serial, key=key)) == summary(sorted(concurrent, key=key))
    for outputs, kwargs in concurrent:
        assert kwargs["extra_info"]["source"] == "keep"
        assert kwargs["reward_baselines"].dtype == torch.float32
        assert "asr_resolve_greedy" not in kwargs
        if segment_cf:
            assert len(kwargs["extra_info"]["greedy_reward"]["segcf_greedy_texts"]) == len(rows)
            assert all(output.extra_fields["reward_extra_info"]["segcf_d"] != 0 for output in outputs)
            assert float(kwargs["reward_baselines"]) == pytest.approx(
                0.35 * kwargs["extra_info"]["greedy_reward"]["score"]
            )
    assert sorted(map(str, serial_calls)) == sorted(map(str, concurrent_calls))
    assert concurrent_calls.count(None) == 1


@pytest.mark.parametrize("trace", [False, True])
def test_greedy_and_samples_overlap_even_with_trace(multi_turn_loop, monkeypatch, trace):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True}}
    loop.rollout_config.prompt_length = 512
    started = None

    async def generate(**kwargs):
        nonlocal started
        if started is None:
            started = asyncio.Event()
        params = kwargs["sampling_params"]
        if params.get("temperature") == 0:
            await asyncio.wait_for(started.wait(), timeout=1)
        else:
            started.set()
        index = 0 if kwargs["audio_data"][0][0] == 16 else 1
        params.pop("max_tokens")
        return SimpleNamespace(token_ids=generated[index], log_probs=[-0.1] * len(generated[index]), extra_fields={})

    records, _ = run(loop, rows, monkeypatch, trace=trace, generate=generate)
    assert len(records) == N


@pytest.mark.parametrize("cancel_sample", [False, True])
def test_greedy_failure_settles_prompt_and_all_samples(multi_turn_loop, monkeypatch, cancel_sample):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    started = None

    async def greedy(prompt):
        await started.wait()
        raise RuntimeError("greedy failed")

    async def sample(params, **kwargs):
        started.set()
        if cancel_sample and kwargs["session_id"] == 0:
            raise asyncio.CancelledError()
        await kwargs["asr_resolve_greedy"]()

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        with pytest.raises(RuntimeError, match="greedy failed"):
            await asyncio.wait_for(worker._run_prompt(parent(rows), {}, {"validate": False}), timeout=1)
        assert not worker._greedy_tasks
        assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    asyncio.run(main())
    assert not records
    assert queue.async_kv_put.await_args.kwargs == {
        "key": "parent",
        "partition_id": "train",
        "tag": {"status": "failure"},
    }


@pytest.mark.parametrize("trace", [False, True])
def test_non_asr_agent_overlaps_and_receives_baseline_before_postprocess(multi_turn_loop, monkeypatch, trace):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    started = None

    async def greedy(prompt):
        await asyncio.wait_for(started.wait(), timeout=1)
        return {"extra_info": {"greedy_hyp": "baseline"}, "reward_baselines": torch.tensor(0.5)}

    async def sample(params, **kwargs):
        assert "asr_resolve_greedy" not in kwargs
        started.set()
        return SimpleNamespace(response_ids=[1])

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        await asyncio.wait_for(
            worker._run_prompt({**parent(rows), "agent_name": "other"}, {}, {"validate": False}, trace), timeout=1
        )
        assert not worker._greedy_tasks

    asyncio.run(main())
    assert worker.traces == [("other", trace)] * N
    assert len(records) == N
    assert all(float(kwargs["reward_baselines"]) == 0.5 for _, kwargs in records)
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}


def test_cancelled_sample_does_not_cancel_siblings_baseline(multi_turn_loop, monkeypatch):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    started = None

    async def greedy(prompt):
        await started.wait()
        return {"reward_baselines": torch.tensor(0.5)}

    async def sample(params, **kwargs):
        if kwargs["session_id"] == 0:
            raise asyncio.CancelledError()
        started.set()
        await kwargs["asr_resolve_greedy"]()
        return SimpleNamespace(response_ids=[1])

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        await asyncio.wait_for(worker._run_prompt(parent(rows), {}, {"validate": False}), timeout=1)
        assert not worker._greedy_tasks

    asyncio.run(main())
    assert len(records) == N - 1
    assert all(float(kwargs["reward_baselines"]) == 0.5 for _, kwargs in records)
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "failure"}


def test_prompt_cancellation_drains_children_and_marks_failure(multi_turn_loop, monkeypatch):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    started = None
    cancelled = []

    async def greedy(prompt):
        try:
            await asyncio.Future()
        finally:
            cancelled.append("greedy")

    async def sample(params, **kwargs):
        try:
            started.set()
            await asyncio.Future()
        finally:
            cancelled.append(kwargs["session_id"])

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        task = asyncio.create_task(worker._run_prompt(parent(rows), {}, {"validate": False}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert not worker._greedy_tasks
        assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    asyncio.run(main())
    assert len(cancelled) == N + 1
    assert not records
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "failure"}


@pytest.mark.parametrize("agent_name", ["asr", "other"])
def test_failed_greedy_cancels_stalled_decoders(multi_turn_loop, monkeypatch, agent_name):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    started = None
    cancelled = []

    async def greedy(prompt):
        await started.wait()
        raise RuntimeError("greedy failed")

    async def sample(params, **kwargs):
        try:
            started.set()
            await asyncio.Future()
        finally:
            cancelled.append(kwargs["session_id"])

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        with pytest.raises(RuntimeError, match="greedy failed"):
            await asyncio.wait_for(
                worker._run_prompt({**parent(rows), "agent_name": agent_name}, {}, {"validate": False}), timeout=1
            )
        assert not worker._greedy_tasks
        assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    asyncio.run(main())
    assert len(cancelled) == N
    assert not records
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "failure"}


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("agent_name", ["asr", "other"])
def test_framework_registry_and_trace_path_remain_concurrent(multi_turn_loop, monkeypatch, trace, agent_name):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    source = Path(__file__).parents[3] / "verl/experimental/agent_loop/agent_loop.py"
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AgentLoopWorker")
    method = next(
        node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_agent_loop"
    )
    traces, agents = [], []

    @contextmanager
    def trace_context(**kwargs):
        traces.append(kwargs)
        yield

    def instantiate(config, **kwargs):
        agents.append(config)
        return worker.sample_agent

    namespace = {
        "Any": Any,
        "_InternalAgentLoopOutput": object,
        "rollout_trace_attr": trace_context,
        "_agent_loop_registry": {"asr": "registered-asr", "other": "registered-other"},
        "hydra": SimpleNamespace(utils=SimpleNamespace(instantiate=instantiate)),
        "DictConfigWrap": lambda config: config,
        "ToolListWrap": lambda tools: tools,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    monkeypatch.setattr(type(worker).__mro__[1], "_run_agent_loop", namespace["_run_agent_loop"])
    for key in ("llm_client", "tokenizer", "processor", "hf_model_type", "dataset_cls", "tools"):
        setattr(worker, key, None)
    started = None

    async def greedy(prompt):
        await asyncio.wait_for(started.wait(), timeout=1)
        return {"reward_baselines": torch.tensor(0.5)}

    async def sample(params, **kwargs):
        started.set()
        if agent_name == "asr":
            await kwargs["asr_resolve_greedy"]()
        return SimpleNamespace(response_ids=[1])

    worker._greedy_fields = greedy
    worker.sample_agent = SimpleNamespace(run=sample)

    async def main():
        nonlocal started
        started = asyncio.Event()
        trajectory = {"validate": False, "step": 1, "sample_index": 0, "rollout_n": N}
        await asyncio.wait_for(
            worker._run_prompt({**parent(rows), "agent_name": agent_name}, {}, trajectory, trace), timeout=1
        )

    asyncio.run(main())
    assert agents == ["registered-" + agent_name] * N
    assert len(traces) == len(records) == N
    assert all(item["trace"] == trace for item in traces)
    assert all(float(kwargs["reward_baselines"]) == 0.5 for _, kwargs in records)
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}


@pytest.mark.parametrize("validate,estimator", [(True, "remax"), (False, "grpo")])
def test_validation_and_other_estimators_do_not_start_baseline(multi_turn_loop, monkeypatch, validate, estimator):
    loop, rows, _ = multi_turn_loop
    worker, records, queue = make_worker(loop, monkeypatch)
    worker.config.algorithm.adv_estimator = estimator
    worker._greedy_fields = AsyncMock(side_effect=AssertionError("unexpected baseline"))
    worker.sample_agent = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(response_ids=[1])))
    asyncio.run(worker._run_prompt(parent(rows), {}, {"validate": validate}, trace=True))
    worker._greedy_fields.assert_not_called()
    assert len(records) == N
    assert all("reward_baselines" not in kwargs for _, kwargs in records)
    assert queue.async_kv_put.await_args.kwargs == {
        "key": "parent",
        "partition_id": "val" if validate else "train",
        "tag": {"status": "finished"},
    }
