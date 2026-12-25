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
from types import MethodType, SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from pydantic import BaseModel
from tensordict import TensorDict
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_segment_cf import cf_loop, historical_scores, options, run_training  # noqa: F401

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
    worker = loop.run.__globals__["ASRWorker"]()
    worker.config = loop.config
    worker.make_agent = lambda: loop
    base_worker = type(worker).__mro__[1]
    original_dispatch = base_worker._run_prompt

    async def dispatch(self, prompt, sampling_params, trajectory, trace=False):
        fields = await prompt["asr_resolve_greedy"]()
        forwarded = {**prompt, **fields}
        forwarded.pop("asr_resolve_greedy", None)
        result = await loop.run({"logprobs": True}, asr_validate=False, **forwarded)
        return forwarded, result

    parent = {
        **rows[0],
        "asr_segments": rows,
        "reward_model": {"ground_truth": "the cat sat on the mat"},
        "uid": "parent",
        "agent_name": "asr",
    }
    try:
        base_worker._run_prompt = dispatch
        forwarded, result = asyncio.run(worker._run_prompt(parent, {}, {"validate": False}))
    finally:
        base_worker._run_prompt = original_dispatch
        loop.greedy_baseline = original
    return forwarded, result if isinstance(result, list) else [result]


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


@pytest.mark.parametrize("counterfactual", [False, True])
def test_rs6_frozen_rewards_bridge_mixed_parent_tq_advantages(request, tq_runtime, advantage_pipeline, counterfactual):
    loop, rows = request.getfixturevalue("cf_loop")
    frozen_scores = request.getfixturevalue("historical_scores")
    frozen = Path(__file__).with_name("fixtures") / "segcf_152a26f3c_agent_loop.txt"
    source = next(
        node
        for node in ast.parse(frozen.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRAgentLoop"
    )
    methods = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name in {"greedy_baseline", "_counterfactual", "run"}
    ]
    namespace = dict(loop.run.__globals__)
    namespace.update(
        cf_beta=lambda config: config["asr"]["segment_cf"]["beta"] if config["asr"]["segment_cf"]["enable"] else 0.0,
        cf_single_segment=lambda config: False,
        counterfactual_scores=frozen_scores,
        credit_beta=lambda config: 0.0,
        credit_reward=lambda config: "shared",
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(frozen), "exec"), namespace)
    original = {name: getattr(loop, name, None) for name in ("greedy_baseline", "_counterfactual", "run")}
    packed = []
    for legacy in (True, False):
        rewards, baselines, masks, identities, keys = [], [], [], [], []
        for count, baseline in ((1, 0.125), (2, 0.375)):
            try:
                for name, method in original.items():
                    if legacy:
                        setattr(loop, name, MethodType(namespace[name], loop))
                    elif method is not None:
                        setattr(loop, name, method)
                    elif hasattr(loop, name):
                        delattr(loop, name)
                asr = {"segment_cf": {"enable": counterfactual, "alpha": 1.0 if legacy else 0.0, "beta": 1.0}}
                forwarded, results = run_worker_training(loop, rows[:count], asr, baseline)
                if legacy and counterfactual and count > 1:
                    for output in results:
                        output.reward_score -= output.extra_fields["reward_extra_info"]["score"]
                    forwarded["reward_baselines"] = torch.tensor(0.0)
                output_class = tq_runtime[0]["AgentLoopOutput"]
                outputs = [output_class(**{**vars(output), "metrics": vars(output.metrics)}) for output in results]
                tq_runtime[1].reset_mock()
                fields = postprocess(tq_runtime, outputs, reward_baselines=forwarded["reward_baselines"])
                for index in range(count):
                    rewards.append(fields["rm_scores"][index])
                    baselines.append(fields["reward_baselines"][index])
                    masks.append(fields["response_mask"][index])
                    identities.append(f"parent{count}")
                    keys.append(f"parent{count}_3_{index}")
            finally:
                for name, method in original.items():
                    if method is not None:
                        setattr(loop, name, method)
                    elif hasattr(loop, name):
                        delattr(loop, name)
        data = DataProto(
            batch=TensorDict(
                {
                    "token_level_rewards": torch.nn.utils.rnn.pad_sequence(rewards, batch_first=True),
                    "reward_baselines": torch.stack(baselines),
                    "response_mask": torch.nn.utils.rnn.pad_sequence(masks, batch_first=True),
                },
                batch_size=[3],
            ),
            non_tensor_batch={"uid": np.array(identities, dtype=object)},
        )
        result = advantage_pipeline(data, keys, core_algos.AdvantageEstimator.REMAX)
        packed.append(result.batch)
    for name in ("token_level_rewards", "reward_baselines", "response_mask", "advantages"):
        assert torch.allclose(packed[0][name], packed[1][name], atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_weighted_rewards_baselines_and_remax_advantages_through_tq(cf_loop, tq_runtime, alpha, count, enabled, beta):  # noqa: F811
    loop, rows = cf_loop
    asr = {"segment_cf": {"enable": enabled, "alpha": alpha, "beta": beta}}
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
        expected = weight * (global_reward - baseline) + beta * delta
        mask = fields["response_mask"][index].unsqueeze(0)
        advantages, _ = compute_remax_outcome_advantage(
            fields["rm_scores"][index].unsqueeze(0), fields["reward_baselines"][index].unsqueeze(0), mask
        )
        assert torch.allclose(advantages, expected * mask, atol=1e-7, rtol=1e-6)
        assert output.reward_score == weight * global_reward + beta * delta
        if enabled and count > 1:
            assert extra["segcf_alpha"] == alpha
            assert extra["segcf_adv_global"] == weight * (global_reward - baseline)
            assert extra["segcf_adv_segment"] == beta * delta
            assert extra["segcf_adv_global"] + extra["segcf_adv_segment"] == expected
            if alpha == 0:
                assert torch.allclose(advantages, beta * delta * mask, atol=1e-7, rtol=1e-6)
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
