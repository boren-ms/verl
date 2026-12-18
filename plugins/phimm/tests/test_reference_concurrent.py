# ruff: noqa: F811
"""Reference trajectories under concurrent ReMax greedy: same rows as the serial (PR #24) scheduling."""

import asyncio
import json

import pytest
import torch
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_concurrent_greedy import make_worker, summary

N = 8
STANDARD = "<src=English><tgt=English>\n<VERBATIM>\n"
PERFECT = {"char": 1.0, "word": 1.0, "word_del": 1.0, "word_ins": 1.0, "word_kw": 1.0}


def setup(loop, rows, monkeypatch, *, inject):
    worker, records, queue = make_worker(loop, monkeypatch)
    worker.config = OmegaConf.merge(
        worker.config,
        {
            "asr": {"reference_trajectory": {"enable": True, "adv_cap": 0.5, "clamp_negative": True}},
            "actor_rollout_ref": {"rollout": {"n": N, "response_length": 1024, "custom": {"stop_token_ids": [101]}}},
        },
    )
    loop.config = worker.config
    worker.tokenizer = loop.tokenizer
    # A standard header makes the greedy response a valid reference template.
    monkeypatch.setattr(loop.tokenizer, "decode", lambda tokens, **kwargs: f"{STANDARD}t{tokens[0]}", raising=False)
    reference = rows[0]["reward_model"]["ground_truth"]

    def score(config, row, texts, extra_info=None):
        if texts[0].endswith(reference):
            # The reference scores perfectly unless the test excludes it through its lexical measures.
            return {"score": 0.9, **PERFECT, **({} if inject else {"word_kw": 0.5})}
        greedy = (extra_info or {}).get("greedy_reward")
        return {"score": 0.0 if greedy is None else 0.1, "word": 0.5}

    monkeypatch.setitem(loop.run.__globals__, "score_response", score)
    monkeypatch.setitem(worker._reference_plan.__globals__, "score_response", score)
    prompt = {
        **rows[0],
        "asr_segments": rows[:1],
        "asr_validate": False,
        "agent_name": "asr",
        "extra_info": {"id": "row", "language": "English"},
        "uid": "parent",
        "global_steps": 1,
    }
    return worker, records, queue, prompt


async def serial(worker, prompt):
    """PR #24 ordering: greedy and plan first, then __rollout_n__ = 8 (inject) or 7 sessions."""
    fields = await worker._greedy_fields(prompt)
    plan = json.loads(fields["asr_reference_traj"])
    n = plan["session_id"] + 1 if plan["session_id"] >= 0 else plan["n_on_policy"]
    future = asyncio.get_running_loop().create_future()
    future.set_result(fields)
    worker._greedy_tasks = {prompt["uid"]: future}
    try:
        base = type(worker).__mro__[1]._run_prompt
        return await base(worker, {**prompt, **fields, "__rollout_n__": n}, {"logprobs": True}, {"validate": False})
    finally:
        worker._greedy_tasks = {}


def rows_by_session(records):
    return {kwargs["session_id"]: (output, kwargs) for output, kwargs in records}


@pytest.mark.parametrize("inject", [True, False])
def test_concurrent_reference_rows_match_serial_scheduling(multi_turn_loop, monkeypatch, inject):
    loop, rows, _ = multi_turn_loop
    worker, records, queue, prompt = setup(loop, rows, monkeypatch, inject=inject)
    asyncio.run(serial(worker, prompt))
    expected = rows_by_session(records)
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}

    worker, records, queue, prompt = setup(loop, rows, monkeypatch, inject=inject)
    asyncio.run(type(worker)._run_prompt(worker, prompt, {"logprobs": True}, {"validate": False}))
    actual = rows_by_session(records)
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}
    assert not worker._greedy_tasks

    # Injected: 7 on-policy rows + the reference as session 7. Excluded: the reference slot writes nothing.
    assert sorted(actual) == sorted(expected) == list(range(N if inject else N - 1))
    for session in actual:
        output, kwargs = actual[session]
        assert "asr_resolve_greedy" not in kwargs
        assert int(kwargs["luffy_reference"]) == int(inject and session == N - 1)
        # Scheduling differences only: same outputs and the same per-row fields as the serial ordering.
        assert summary(output) == summary(expected[session][0])
        assert summary({k: v for k, v in kwargs.items()}) == summary(
            {k: v for k, v in expected[session][1].items() if k != "__rollout_n__"}
        )
    plan = json.loads(actual[0][1]["asr_reference_traj"])
    assert plan["prompt_info"]["luffy_inject"] == float(inject)
    for session in range(N - 1):
        info = actual[session][0].extra_fields["reward_extra_info"]
        assert info["luffy_inject"] == float(inject)
        assert info["luffy_onpolicy_adv"] == pytest.approx(0.1)
    if inject:
        reference, kwargs = actual[N - 1]
        assert reference.response_ids == plan["response_ids"] and reference.response_ids[-1] == 101
        assert reference.response_logprobs == [0.0] * len(plan["response_ids"])
        # min(0.9 - 0, 0.5) on top of the greedy baseline 0.
        assert reference.reward_score == 0.5 and float(kwargs["reward_baselines"]) == 0.0
        # Only the greedy baseline decodes besides the seven samples; the reference is teacher-forced.
        assert loop.server_manager.generate.await_count == 2 * N  # serial + concurrent runs
    else:
        assert loop.server_manager.generate.await_count == 2 * N


def test_reference_slot_fails_with_its_greedy_baseline(multi_turn_loop, monkeypatch):
    loop, rows, _ = multi_turn_loop
    worker, records, queue, prompt = setup(loop, rows, monkeypatch, inject=True)

    async def broken(self, row):
        raise RuntimeError("greedy failed")

    monkeypatch.setattr(type(loop), "greedy_baseline", broken)
    with pytest.raises(RuntimeError, match="greedy failed"):
        asyncio.run(type(worker)._run_prompt(worker, prompt, {"logprobs": True}, {"validate": False}))
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "failure"}
    assert not any(int(kwargs.get("luffy_reference", torch.tensor(0))) for _, kwargs in records)


def test_non_asr_agent_is_rejected_before_any_task_and_settles_the_prompt(multi_turn_loop, monkeypatch):
    loop, rows, _ = multi_turn_loop
    worker, records, queue, prompt = setup(loop, rows, monkeypatch, inject=True)

    async def run():
        with pytest.raises(ValueError, match="asr agent loop"):
            await type(worker)._run_prompt(
                worker, {**prompt, "agent_name": "other"}, {"logprobs": True}, {"validate": False}
            )
        # Nothing was started, so nothing can still be running or write after the failure status.
        return [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    assert asyncio.run(run()) == []
    assert [call.kwargs["tag"] for call in queue.async_kv_put.await_args_list] == [{"status": "failure"}]
    assert not getattr(worker, "_greedy_tasks", {}) and not records
    assert loop.server_manager.generate.await_count == 0
