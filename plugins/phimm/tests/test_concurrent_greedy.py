# ruff: noqa: F811
"""ReMax greedy baseline decoded concurrently with the sampled chains must match the serial path."""

import asyncio
import copy
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401

N = 3


def make_worker(loop, monkeypatch, concurrent):
    worker_cls = loop.run.__globals__["ASRWorker"]
    base = worker_cls.__mro__[1]

    async def base_run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        # Mirrors AgentLoopWorkerTQBase._run_prompt: n sessions share one prompt dict.
        tasks = [
            asyncio.create_task(
                self._run_agent_loop(dict(sampling_params), trajectory=trajectory, trace=trace, session_id=i, **prompt)
            )
            for i in range(N)
        ]
        return await asyncio.gather(*tasks)

    async def base_run_agent_loop(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        output = await self.make_agent().run(sampling_params, **kwargs)
        return await self._agent_loop_postprocess(output, trajectory["validate"], **kwargs)

    monkeypatch.setattr(base, "_run_prompt", base_run_prompt, raising=False)
    monkeypatch.setattr(base, "_run_agent_loop", base_run_agent_loop, raising=False)

    worker = worker_cls()
    worker.config = SimpleNamespace(
        asr={**loop.config.asr, "concurrent_greedy_baseline": concurrent},
        algorithm=SimpleNamespace(adv_estimator="remax"),
    )
    loop.config.asr = worker.config.asr
    worker.make_agent = lambda: loop
    records = []

    async def postprocess(output, validate, **kwargs):
        records.append((output, kwargs))

    worker._agent_loop_postprocess = postprocess
    return worker, records


def scorer(calls):
    def score(config, row, texts, extra_info=None):
        greedy = (extra_info or {}).get("greedy_reward")
        calls.append(copy.deepcopy(greedy))
        return {"score": 0.25 if greedy is None else 0.5 + len(texts) / 10}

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


def run(loop, rows, monkeypatch, concurrent, generate=None):
    loop.server_manager.generate.reset_mock()
    if generate is not None:
        loop.server_manager.generate.side_effect = generate
    worker, records = make_worker(loop, monkeypatch, concurrent)
    calls = []
    loop.run.__globals__["score_response"] = scorer(calls)
    asyncio.run(worker._run_prompt(parent(rows), {"logprobs": True}, {"validate": False}))
    return records, calls


def summary(records):
    out = []
    for outputs, kwargs in sorted(records, key=lambda r: r[1]["session_id"]):
        outputs = outputs if isinstance(outputs, list) else [outputs]
        out.append(
            (
                kwargs["session_id"],
                float(kwargs["reward_baselines"]),
                kwargs["extra_info"],
                [o.response_ids for o in outputs],
                [o.reward_score for o in outputs],
            )
        )
    return out


@pytest.mark.parametrize("context_enabled", [False, True])
def test_concurrent_greedy_matches_serial(multi_turn_loop, monkeypatch, context_enabled):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": context_enabled}}
    loop.rollout_config.prompt_length = 512
    serial, serial_calls = run(loop, rows, monkeypatch, concurrent=False)
    concurrent, concurrent_calls = run(loop, rows, monkeypatch, concurrent=True)
    assert len(serial) == len(concurrent) == N
    assert summary(serial) == summary(concurrent)
    for _, kwargs in concurrent:
        assert kwargs["extra_info"]["source"] == "keep"
        assert kwargs["extra_info"]["greedy_reward"]["score"] == 0.25
        assert kwargs["reward_baselines"].dtype == torch.float32
        assert "asr_resolve_greedy" not in kwargs
    # Every sampled score saw the greedy baseline; the greedy score saw none.
    assert sorted(map(str, serial_calls)) == sorted(map(str, concurrent_calls))
    assert concurrent_calls.count(None) == 1


def test_greedy_and_samples_overlap(multi_turn_loop, monkeypatch):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True}}
    loop.rollout_config.prompt_length = 512
    sampled_started = None

    async def generate(**kwargs):
        nonlocal sampled_started
        if sampled_started is None:
            sampled_started = asyncio.Event()
        params = kwargs["sampling_params"]
        if params.get("temperature") == 0:
            # Serial ReMax would deadlock here: no sample starts before the greedy chain ends.
            await asyncio.wait_for(sampled_started.wait(), timeout=2)
        else:
            sampled_started.set()
        index = 0 if kwargs["audio_data"][0][0] == 16 else 1
        params.pop("max_tokens")
        return SimpleNamespace(token_ids=generated[index], log_probs=[-0.1] * len(generated[index]), extra_fields={})

    records, _ = run(loop, rows, monkeypatch, concurrent=True, generate=generate)
    assert len(records) == N
    # The serial path settles its failed prompt in TransferQueue before re-raising.
    monkeypatch.setitem(sys.modules, "transfer_queue", SimpleNamespace(async_kv_put=AsyncMock()))
    with pytest.raises(TimeoutError):
        sampled_started = None
        run(loop, rows, monkeypatch, concurrent=False, generate=generate)


def test_greedy_failure_fails_every_sample(multi_turn_loop, monkeypatch):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": False}}
    loop.rollout_config.prompt_length = 512

    async def generate(**kwargs):
        params = kwargs["sampling_params"]
        if params.get("temperature") == 0:
            raise RuntimeError("greedy failed")
        params.pop("max_tokens")
        index = 0 if kwargs["audio_data"][0][0] == 16 else 1
        return SimpleNamespace(token_ids=generated[index], log_probs=[-0.1] * len(generated[index]), extra_fields={})

    with pytest.raises(RuntimeError, match="greedy failed"):
        run(loop, rows, monkeypatch, concurrent=True, generate=generate)
