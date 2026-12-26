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
"""Run ASR rewards through production TQ postprocessing without Ray or GPU services."""

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from pydantic import BaseModel
from tensordict import TensorDict
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_concurrent_greedy import make_worker, parent
from test_segment_cf import cf_loop, options, run_training  # noqa: F401

from recipe.phimm.agentic.scoring import _compute_reward_metrics
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import compute_remax_outcome_advantage
from verl.utils.tensordict_utils import list_of_dict_to_tensordict


@pytest.fixture
def tq_runtime():
    """Load complete production output classes and the unmodified postprocess method AST."""
    root = Path(__file__).resolve().parents[3]
    output_path = root / "verl/experimental/agent_loop/agent_loop.py"
    nodes = [
        node
        for node in ast.parse(output_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name in {"AgentLoopMetrics", "AgentLoopOutput"}
    ]
    namespace = {"Any": Any, "Optional": Optional, "BaseModel": BaseModel, "torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(output_path), "exec"), namespace)
    tq_path = root / "verl/trainer/ppo/v1/agent_loop_tq.py"
    worker = next(
        node
        for node in ast.parse(tq_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "AgentLoopWorkerTQBase"
    )
    method = next(
        node
        for node in worker.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_agent_loop_postprocess"
    )
    queue_put = AsyncMock()
    namespace.update(
        logger=logging.getLogger(__name__),
        async_kv_batch_put_verified=queue_put,
        list_of_dict_to_tensordict=list_of_dict_to_tensordict,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(tq_path), "exec"), namespace)
    return namespace, queue_put


def postprocess(tq_runtime, outputs, **sample_kwargs):
    namespace, queue_put = tq_runtime
    worker = SimpleNamespace(
        _compute_score=AsyncMock(),
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=Mock(return_value={}),
        _compute_position_ids=lambda input_ids, *args: torch.arange(input_ids.shape[-1]).unsqueeze(0),
    )
    asyncio.run(
        namespace["_agent_loop_postprocess"](
            worker, outputs, False, uid="parent", session_id=3, global_steps=7, **sample_kwargs
        )
    )
    queue_put.assert_awaited_once()
    receipt = queue_put.call_args.kwargs
    assert receipt["keys"] == [f"parent_3_{index}" for index in range(len(outputs))]
    assert receipt["partition_id"] == "train"
    assert all(tag["status"] == "success" for tag in receipt["tags"])
    return receipt["fields"]


def run_worker_training(loop, rows, asr, baseline_score=0.375):
    """Exercise production ASRWorker baseline preparation with a nonzero test baseline."""
    loop.reset_decode()
    loop.config.asr = asr
    original = loop.greedy_baseline

    async def baseline(row):
        text, result = await original(row)
        result["score"] = baseline_score
        return text, result

    loop.greedy_baseline = baseline
    try:
        # Current production _run_prompt settles sessions instead of returning
        # a prompt. Exercise that real concurrent dispatch with one sample.
        with pytest.MonkeyPatch.context() as monkeypatch:
            worker, records, _ = make_worker(loop, monkeypatch)
            worker.config.actor_rollout_ref.rollout.n = 1
            sample = {**parent(rows), "reward_model": {"ground_truth": "the cat sat on the mat"}}
            asyncio.run(worker._run_prompt(sample, {"logprobs": True}, {"validate": False}))
            assert len(records) == 1
            result, forwarded = records[0]
    finally:
        loop.greedy_baseline = original
    return forwarded, result if isinstance(result, list) else [result]


@pytest.mark.parametrize("apply_single", [False, True])
@pytest.mark.parametrize("alpha,beta", [(0.0, 1.0), (0.5, 1.0), (1.0, 2.0), (1.0, 0.0)])
def test_single_segment_switch_reward_and_advantage_through_tq(cf_loop, tq_runtime, apply_single, alpha, beta):  # noqa: F811
    loop, rows = cf_loop
    # First score is the baseline collector's sentinel, second the true fixed
    # greedy score (opt-in only), and last the sampled whole-chain score.
    values = [0.0, 0.3, 0.8] if apply_single else [0.0, 0.8]
    score = Mock(side_effect=[{"score": value} for value in values])
    loop.run.__globals__["score_response"] = score
    forwarded, results = run_worker_training(
        loop,
        rows[:1],
        {
            "segment_cf": {
                "enable": True,
                "alpha": alpha,
                "beta": beta,
                "apply_to_single_segment": apply_single,
            }
        },
        baseline_score=0.0,
    )
    output_class = tq_runtime[0]["AgentLoopOutput"]
    outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
    fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
    expected_reward = alpha * 0.8 + beta * (0.8 - 0.3) if apply_single else 0.8
    expected_baseline = alpha * 0.3 if apply_single else 0.0
    expected_advantage = (alpha + beta) * (0.8 - 0.3) if apply_single else 0.8
    assert outputs[0].reward_score == pytest.approx(expected_reward)
    assert fields["rm_scores"][0][-1].item() == pytest.approx(expected_reward)
    assert fields["reward_baselines"][0].item() == pytest.approx(expected_baseline)
    mask = fields["response_mask"][0].unsqueeze(0)
    advantages, _ = compute_remax_outcome_advantage(
        fields["rm_scores"][0].unsqueeze(0), fields["reward_baselines"][0].unsqueeze(0), mask
    )
    assert torch.allclose(advantages, expected_advantage * mask, atol=1e-7, rtol=1e-6)
    extra = fields["extra_fields"][0]["reward_extra_info"]
    if apply_single:
        assert extra["segcf_d"] == pytest.approx(0.5)
        assert extra["segcf_K"] == 1
        assert extra["segcf_extra_score_calls"] == 1
        assert extra["segcf_adv_global"] + extra["segcf_adv_segment"] == pytest.approx(expected_advantage)
    else:
        assert not any(key.startswith("segcf") for key in extra)
    assert score.call_count == len(values)


@pytest.mark.parametrize("samples", [3, 8])
def test_single_segment_shared_greedy_cost_counted_once(cf_loop, tq_runtime, monkeypatch, samples):  # noqa: F811
    loop, rows = cf_loop
    loop.config.asr = {"segment_cf": {"enable": True, "alpha": 0.5, "beta": 1.0, "apply_to_single_segment": True}}
    loop.reset_decode()
    original_score = loop.run.__globals__["score_response"]
    score = Mock(wraps=original_score)
    monkeypatch.setitem(loop.run.__globals__, "score_response", score)
    monkeypatch.setitem(loop.run.__globals__, "time", SimpleNamespace(perf_counter=Mock(side_effect=[100.0, 102.5])))
    worker, records, _ = make_worker(loop, monkeypatch)
    worker.config.actor_rollout_ref.rollout.n = samples
    sample = {**parent(rows[:1]), "reward_model": {"ground_truth": "the cat sat on the mat"}}
    asyncio.run(worker._run_prompt(sample, {"logprobs": True}, {"validate": False}))
    assert len(records) == samples
    # Real asr_vote: collector + one shared fixed-greedy rescore + n samples.
    assert score.call_count == samples + 2
    costs, durations = [], []
    for result, forwarded in sorted(records, key=lambda record: record[1]["session_id"]):
        greedy = forwarded["extra_info"]["greedy_reward"]
        assert greedy["score"] == 0.0
        assert greedy["segcf_single_R_greedy"] == pytest.approx(0.05)
        assert forwarded["reward_baselines"].item() == pytest.approx(0.025)
        output_class = tq_runtime[0]["AgentLoopOutput"]
        output = output_class(**{**vars(result), "metrics": vars(result.metrics)})
        tq_runtime[1].reset_mock()
        fields = postprocess(tq_runtime, [output], reward_baselines=forwarded["reward_baselines"])
        extra = fields["extra_fields"][0]["reward_extra_info"]
        costs.append(extra["segcf_extra_score_calls"])
        durations.append(extra["segcf_extra_seconds"])
    assert costs == [1] + [0] * (samples - 1)
    assert durations == [2.5] + [0.0] * (samples - 1)
    metrics = _compute_reward_metrics({"segcf_extra_score_calls": costs, "segcf_extra_seconds": durations})
    assert metrics["reward-aux/segcf_extra_score_calls/sum"] == score.call_count - (samples + 1) == 1
    assert metrics["reward-aux/segcf_extra_seconds/sum"] == 2.5


@pytest.fixture
def advantage_pipeline():
    """Load production dispatchers without importing GPU trainer dependencies."""
    root = Path(__file__).resolve().parents[3]
    namespace = {"core_algos": core_algos, "AdvantageEstimator": core_algos.AdvantageEstimator, "torch": torch}
    for relative_path, function_name in [
        ("verl/trainer/ppo/ray_trainer.py", "compute_advantage"),
        ("verl/trainer/ppo/v1/utils.py", "compute_advantage_for_multi_trajectories"),
    ]:
        path = root / relative_path
        function = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["compute_advantage_for_multi_trajectories"]


def test_n4_n5_scale_mixed_k1_k6_through_production_dispatch(cf_loop, tq_runtime, advantage_pipeline):  # noqa: F811
    loop, rows = cf_loop
    receipts = []
    for alpha, beta in [(0.5, 1.0), (1.0, 2.0)]:
        rewards, baselines, masks, expected, keys, uids = [], [], [], [], [], []
        for count in [1, 6]:
            forwarded, results = run_worker_training(
                loop,
                (rows * 3)[:count],
                {"segment_cf": {"enable": True, "alpha": alpha, "beta": beta, "apply_to_single_segment": True}},
            )
            output_class = tq_runtime[0]["AgentLoopOutput"]
            outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
            tq_runtime[1].reset_mock()
            fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
            greedy = forwarded["extra_info"]["greedy_reward"]
            baseline = greedy["segcf_single_R_greedy"] if count == 1 else greedy["score"]
            for index in range(count):
                extra = fields["extra_fields"][index]["reward_extra_info"]
                assert fields["rm_scores"][index][-1] == pytest.approx(alpha * extra["score"] + beta * extra["segcf_d"])
                assert fields["reward_baselines"][index] == pytest.approx(alpha * baseline)
                rewards.append(torch.nn.functional.pad(fields["rm_scores"][index], (0, 2)))
                masks.append(torch.nn.functional.pad(fields["response_mask"][index], (0, 2)))
                baselines.append(fields["reward_baselines"][index])
                expected.append(alpha * (extra["score"] - baseline) + beta * extra["segcf_d"])
                keys.append(f"parent{count}_3_{index}")
                uids.append(f"parent{count}")
        mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
        data = DataProto(
            batch=TensorDict(
                {
                    "token_level_rewards": torch.nn.utils.rnn.pad_sequence(rewards, batch_first=True),
                    "reward_baselines": torch.stack(baselines),
                    "response_mask": mask,
                },
                batch_size=[7],
            ),
            non_tensor_batch={"uid": np.array(uids, dtype=object)},
        )
        result = advantage_pipeline(data, keys, core_algos.AdvantageEstimator.REMAX)
        assert torch.allclose(result.batch["advantages"], torch.tensor(expected).unsqueeze(-1) * mask, atol=1e-7)
        receipts.append(result.batch)
    for key in ["token_level_rewards", "reward_baselines", "advantages"]:
        assert torch.allclose(receipts[1][key], 2 * receipts[0][key], atol=1e-7)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
def test_mixed_k_batch_through_production_remax_dispatch(request, tq_runtime, advantage_pipeline, alpha):
    loop, rows = request.getfixturevalue("cf_loop")
    baselines, rewards, masks, expected_advantages, keys = [], [], [], [], []
    baseline = 0.375
    for count in [1, 2]:
        forwarded, results = run_worker_training(
            loop, rows[:count], {"segment_cf": {"enable": True, "alpha": alpha, "beta": 0.5}}, baseline
        )
        output_class = tq_runtime[0]["AgentLoopOutput"]
        outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
        tq_runtime[1].reset_mock()
        fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
        for index in range(count):
            extra = fields["extra_fields"][index]["reward_extra_info"]
            weight = 1.0 if count == 1 else alpha
            baselines.append(fields["reward_baselines"][index])
            rewards.append(torch.nn.functional.pad(fields["rm_scores"][index], (0, 2)))
            masks.append(torch.nn.functional.pad(fields["response_mask"][index], (0, 2)))
            expected_advantages.append(weight * (extra["score"] - baseline) + 0.5 * extra.get("segcf_d", 0.0))
            keys.append(f"parent{count}_3_{index}")
    response_mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
    data = DataProto(
        batch=TensorDict(
            {
                "token_level_rewards": torch.nn.utils.rnn.pad_sequence(rewards, batch_first=True),
                "reward_baselines": torch.stack(baselines),
                "response_mask": response_mask,
            },
            batch_size=[3],
        ),
        non_tensor_batch={"uid": np.array(["one", "two", "two"], dtype=object)},
    )
    result = advantage_pipeline(data, keys, core_algos.AdvantageEstimator.REMAX)
    expected = torch.tensor(expected_advantages).unsqueeze(-1) * response_mask
    assert torch.allclose(result.batch["advantages"], expected, atol=1e-7, rtol=1e-6)
    assert torch.equal(torch.stack(baselines), torch.tensor([baseline, alpha * baseline, alpha * baseline]))


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
def test_weighted_rewards_baselines_and_remax_advantages_through_tq(cf_loop, tq_runtime, alpha, count, enabled):  # noqa: F811
    loop, rows = cf_loop
    asr = {"segment_cf": {"enable": enabled, "alpha": alpha, "beta": 0.5}}
    forwarded, results = run_worker_training(loop, rows[:count], asr)
    baseline = 0.375
    weight = alpha if enabled and count > 1 else 1.0
    assert forwarded["extra_info"]["greedy_reward"]["score"] == baseline
    assert forwarded["reward_baselines"].item() == weight * baseline
    output_class = tq_runtime[0]["AgentLoopOutput"]
    outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
    fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
    for index, output in enumerate(outputs):
        extra = fields["extra_fields"][index]["reward_extra_info"]
        global_reward = extra["score"]
        delta = extra.get("segcf_d", 0.0)
        expected = weight * (global_reward - baseline) + 0.5 * delta
        mask = fields["response_mask"][index].unsqueeze(0)
        advantages, _ = compute_remax_outcome_advantage(
            fields["rm_scores"][index].unsqueeze(0), fields["reward_baselines"][index].unsqueeze(0), mask
        )
        assert torch.allclose(advantages, expected * mask, atol=1e-7, rtol=1e-6)
        assert output.reward_score == weight * global_reward + 0.5 * delta
        if enabled and count > 1:
            assert extra["segcf_alpha"] == alpha
            assert extra["segcf_adv_global"] == weight * (global_reward - baseline)
            assert extra["segcf_adv_segment"] == 0.5 * delta
            assert extra["segcf_adv_global"] + extra["segcf_adv_segment"] == expected
            if alpha == 0:
                assert torch.allclose(advantages, 0.5 * delta * mask, atol=1e-7, rtol=1e-6)
        else:
            assert "segcf_alpha" not in extra


def test_alpha_half_matches_hand_calculated_advantage_components(cf_loop, tq_runtime):  # noqa: F811
    loop, rows = cf_loop
    loop.run.__globals__["score_response"] = Mock(
        side_effect=[{"score": 1.5}, {"score": 6.0}, {"score": 2.0}, {"score": 4.0}, {"score": 1.0}]
    )
    forwarded, results = run_worker_training(
        loop, rows, {"segment_cf": {"enable": True, "alpha": 0.5, "beta": 0.5}}, baseline_score=1.5
    )
    output_class = tq_runtime[0]["AgentLoopOutput"]
    outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
    fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
    assert [output.reward_score for output in outputs] == [4.0, 2.5]
    for index, expected in enumerate([3.25, 1.75]):
        mask = fields["response_mask"][index].unsqueeze(0)
        advantages, _ = compute_remax_outcome_advantage(
            fields["rm_scores"][index].unsqueeze(0), fields["reward_baselines"][index].unsqueeze(0), mask
        )
        assert torch.equal(advantages, expected * mask)
    extras = [fields["extra_fields"][index]["reward_extra_info"] for index in range(2)]
    metrics = _compute_reward_metrics({key: [extra[key] for extra in extras] for key in extras[1]})
    assert metrics["reward-core/segcf_alpha/mean"] == 0.5
    assert metrics["reward-core/segcf_adv_global/mean"] == 2.25
    assert metrics["reward-core/segcf_adv_segment/mean"] == 0.25


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
def test_asr_rewards_and_metrics_survive_real_tq_packing(cf_loop, tq_runtime, count, enabled):  # noqa: F811
    loop, rows = cf_loop
    _, result = run_training(loop, rows[:count], options() if enabled else {})
    results = result if isinstance(result, list) else [result]
    output_class = tq_runtime[0]["AgentLoopOutput"]
    outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
    expected_rewards = [output.reward_score for output in outputs]
    expected_extras = [output.extra_fields["reward_extra_info"].copy() for output in outputs]
    if enabled and count > 1:
        assert expected_rewards[0] != expected_rewards[1]
    fields = postprocess(tq_runtime, outputs)
    for index, (reward, extra) in enumerate(zip(expected_rewards, expected_extras, strict=True)):
        assert outputs[index].reward_score == reward
        assert fields["rm_scores"][index][-1].item() == pytest.approx(reward)
        assert fields["extra_fields"][index]["reward_extra_info"] == extra
        assert torch.equal(fields["loss_mask"][index], fields["response_mask"][index])
    packed_extras = [fields["extra_fields"][index]["reward_extra_info"] for index in range(count)]
    if enabled and count > 1:
        assert sum("segcf_K" in extra for extra in packed_extras) == 1
        assert packed_extras[0]["segcf_interaction"] == expected_extras[0]["segcf_interaction"]
        metrics = _compute_reward_metrics(
            {key: [extra[key] for extra in packed_extras if key in extra] for key in packed_extras[0]}
        )
        assert metrics["reward-aux/segcf_extra_score_calls/sum"] == count + 1
        assert metrics["reward-aux/segcf_extra_seconds/sum"] == expected_extras[0]["segcf_extra_seconds"]
    else:
        assert all(not any(key.startswith("segcf") for key in extra) for extra in packed_extras)


@pytest.mark.parametrize("final_reward", [0.8, 0.0])
def test_generic_precomputed_rewards_preserved_and_only_missing_rewards_inherit(tq_runtime, final_reward):
    output_class = tq_runtime[0]["AgentLoopOutput"]
    rewards = [0.0, -0.7, None, final_reward]
    outputs = [
        output_class(
            prompt_ids=[10],
            response_ids=[20, 21],
            response_mask=[1, 1],
            reward_score=reward,
            metrics={},
            extra_fields={"reward_extra_info": {"segment": index}},
        )
        for index, reward in enumerate(rewards)
    ]
    fields = postprocess(tq_runtime, outputs)
    expected = [0.0, -0.7, final_reward, final_reward]
    assert [output.reward_score for output in outputs] == expected
    assert [output.extra_fields["reward_extra_info"]["segment"] for output in outputs] == [0, 1, 3, 3]
    assert [fields["rm_scores"][index][-1].item() for index in range(4)] == pytest.approx(expected)
