# ruff: noqa: F811
"""Every enabled ReMax group has sampled sessions and one formatted reference trajectory."""

import asyncio

import pytest
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_concurrent_greedy import make_worker, serial_reference, summary

from recipe.phimm.agentic.reference_traj import format_reference, luffy_reward_metrics, split_reward_infos
from recipe.phimm.data.prompts import get_task_prompt

N = 8
STANDARD = "<src=English><tgt=English>\n<VERBATIM>\n"


def setup(loop, rows, monkeypatch):
    worker, records, queue = make_worker(loop, monkeypatch)
    worker.config = OmegaConf.merge(
        worker.config,
        {
            "asr": {"reference_trajectory": {"enable": True}},
            "actor_rollout_ref": {"rollout": {"n": N, "response_length": 768, "custom": {"stop_token_ids": [101]}}},
        },
    )
    loop.config = worker.config
    loop.rollout_config.prompt_length = 1024
    worker.tokenizer = loop.tokenizer
    monkeypatch.setattr(
        loop.tokenizer,
        "decode",
        lambda tokens, **kwargs: (
            "".join(chr(token - 256) for token in tokens if token != 101) if len(tokens) > 3 else STANDARD + "sample"
        ),
    )
    scores = {"reference": 0.9}

    def score(config, row, texts, extra_info=None):
        reference = all("RAW" in text for text in texts)
        if reference:
            scores["reference_texts"] = texts
        return {"score": scores["reference"] if reference else (0.1 if extra_info.get("greedy_reward") else 0.0)}

    monkeypatch.setitem(loop.run.__globals__, "score_response", score)
    monkeypatch.setitem(worker._reference_plan.__globals__, "score_response", score)
    prompt = {
        **rows[0],
        "text": "RAW single reference",
        "prompt": [{"role": "user", "content": get_task_prompt(style="verb", language="English")}],
        "asr_segments": [{}],
        "asr_validate": False,
        "agent_name": "asr",
        "extra_info": {"id": "row", "language": "English"},
        "uid": "parent",
        "global_steps": 1,
    }
    return worker, records, queue, prompt, scores


@pytest.mark.parametrize("reward", [0.9, 0.2, -0.3])
@pytest.mark.parametrize("length", [10, 900])
def test_single_segment_injects_n_minus_one_samples_and_one_reference(multi_turn_loop, monkeypatch, reward, length):
    loop, rows, _ = multi_turn_loop
    worker, records, queue, prompt, scores = setup(loop, rows, monkeypatch)
    prompt["text"] = "RAW " + "x" * length
    scores["reference"] = reward
    asyncio.run(worker._run_prompt(prompt, {"logprobs": True}, {"validate": False}))
    actual = {kwargs["session_id"]: (output, kwargs) for output, kwargs in records}
    assert sorted(actual) == list(range(N))
    assert [int(actual[index][1]["luffy_reference"]) for index in range(N)] == [0] * (N - 1) + [1]
    reference, kwargs = actual[N - 1]
    expected = loop.tokenizer.encode(format_reference(prompt["text"], prompt, worker.config)) + [101]
    assert reference.response_ids == expected[:768]
    expected_text = loop.tokenizer.decode(expected[:768]) if len(expected) > 768 else STANDARD + prompt["text"]
    assert scores["reference_texts"] == [expected_text]
    assert reference.response_logprobs == [0.0] * len(reference.response_ids)
    assert reference.reward_score - float(kwargs["reward_baselines"]) == pytest.approx(max(0.0, min(reward, 0.5)))
    assert loop.server_manager.generate.await_count == N
    assert queue.async_kv_put.await_args.kwargs["tag"] == {"status": "finished"}
    assert not worker._greedy_tasks
    sampled, references = split_reward_infos([output.extra_fields["reward_extra_info"] for output, _ in records])
    assert not any(key.startswith("luffy_") for key in sampled)
    assert luffy_reward_metrics(references) == {
        "luffy/ref_count": 1.0,
        "luffy/ref_adv_mean": max(0.0, min(reward, 0.5)),
        "luffy/ref_truncated_frac": float(len(expected) > 768),
    }


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("counterfactual", [False, True])
@pytest.mark.parametrize(
    "source,chain_size", [("none", -1), ("reference", -1), ("generated", -1), ("generated", 1), ("generated", 2)]
)
def test_multisegment_injects_segment_references(
    multi_turn_loop, monkeypatch, count, source, chain_size, counterfactual
):
    loop, rows, _ = multi_turn_loop
    worker, records, _, prompt, _ = setup(loop, rows, monkeypatch)
    worker.config.asr.context_aware = {"enable": True, "training_source": source, "chain_size": chain_size}
    worker.config.asr.segment_cf = {"enable": counterfactual, "alpha": 0.5, "beta": 0.25}
    prompt["extra_info"]["segment_reference_texts"] = [f"RAW part {index}" for index in range(count)]
    prompt["asr_segments"] = [
        {**rows[index % len(rows)], "prompt": prompt["prompt"], "asr_reference_text": f"context {index}"}
        for index in range(count)
    ]
    asyncio.run(worker._run_prompt(prompt, {"logprobs": True}, {"validate": False}))
    actual = {kwargs["session_id"]: (output, kwargs) for output, kwargs in records}
    assert sorted(actual) == list(range(N))
    outputs, kwargs = actual[N - 1]
    assert int(kwargs["luffy_reference"]) == 1 and len(outputs) == count
    advantage = 0.45 if counterfactual else 0.5
    for index, output in enumerate(outputs):
        expected = STANDARD + prompt["extra_info"]["segment_reference_texts"][index]
        assert output.response_ids == loop.tokenizer.encode(expected) + [101]
        assert output.reward_score == pytest.approx(advantage)
        assert output.extra_fields["asr_segment_index"] == index
        assert output.extra_fields["asr_num_segments"] == count
        previous = output.extra_fields["asr_previous_context"]
        if source == "none" or index == 0 or (source == "generated" and chain_size != -1 and index % chain_size == 0):
            assert previous == ""
        else:
            text = f"context {index - 1}" if source == "reference" else f"RAW part {index - 1}"
            assert previous == f"Previous context: {text}"
    assert loop.server_manager.generate.await_count == N * count
    _, references = split_reward_infos([output.extra_fields["reward_extra_info"] for output in outputs])
    assert luffy_reward_metrics(references) == {
        "luffy/ref_count": 1.0,
        "luffy/ref_adv_mean": pytest.approx(advantage),
        "luffy/ref_truncated_frac": 0.0,
    }


@pytest.mark.parametrize("count", [1, 2, 3])
def test_disabled_reference_matches_standard_rollout(multi_turn_loop, monkeypatch, count):
    loop, rows, _ = multi_turn_loop
    worker, records, _, prompt, _ = setup(loop, rows, monkeypatch)
    worker.config.asr.reference_trajectory.enable = False
    prompt["asr_segments"] = [rows[index % len(rows)] for index in range(count)]
    asyncio.run(serial_reference(worker, prompt, {"logprobs": True}, {"validate": False}))
    expected = summary({kwargs["session_id"]: output for output, kwargs in records})
    records.clear()
    asyncio.run(worker._run_prompt(prompt, {"logprobs": True}, {"validate": False}))
    assert summary({kwargs["session_id"]: output for output, kwargs in records}) == expected
    assert len(records) == N
    for outputs, kwargs in records:
        assert "asr_reference_traj" not in kwargs and "luffy_reference" not in kwargs
        for output in outputs if isinstance(outputs, list) else [outputs]:
            assert not any(key.startswith("luffy_") for key in output.extra_fields["reward_extra_info"])
