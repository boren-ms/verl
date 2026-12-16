"""Run ASR rewards through production TQ postprocessing without Ray or GPU services."""

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from pydantic import BaseModel
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_segment_cf import cf_loop, options, run_training  # noqa: F401

from recipe.phimm.agentic.scoring import _compute_reward_metrics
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


def postprocess(tq_runtime, outputs):
    namespace, queue_put = tq_runtime
    worker = SimpleNamespace(
        _compute_score=AsyncMock(),
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=Mock(return_value={}),
        _compute_position_ids=lambda input_ids, *args: torch.arange(input_ids.shape[-1]).unsqueeze(0),
    )
    asyncio.run(
        namespace["_agent_loop_postprocess"](worker, outputs, False, uid="parent", session_id=3, global_steps=7)
    )
    queue_put.assert_awaited_once()
    receipt = queue_put.call_args.kwargs
    assert receipt["keys"] == [f"parent_3_{index}" for index in range(len(outputs))]
    assert receipt["partition_id"] == "train"
    assert all(tag["status"] == "success" for tag in receipt["tags"])
    return receipt["fields"]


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
