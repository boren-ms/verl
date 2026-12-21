"""CPU 回归：F2 默认逐位不变、逐段检测和同 prompt 的奖励替换。"""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from recipe.phimm.agentic.loopguard import loopguard_rewards, response_loop_metrics
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

ROOT = Path(__file__).resolve().parents[3]
PHIMM = ROOT / "plugins/phimm/src/recipe/phimm"


@pytest.mark.parametrize("count,expected", [(0, 0), (4, 0), (5, 0), (6, 0.5), (7, 2 / 3)])
def test_token_rep5_boundary(count, expected):
    check = response_loop_metrics([42] * count)
    assert check["token_rep5"] == pytest.approx(expected)
    assert check["high_repetition"] is (count >= 7)


@pytest.mark.parametrize("count,capped", [(767, False), (768, True), (769, True)])
def test_token_cap_boundary_includes_eos(count, capped):
    eos_token_id = 100000
    check = response_loop_metrics([*range(count - 1), eos_token_id])
    assert check["token_count"] == count
    assert check["hit_token_cap"] is capped
    assert check["token_rep5"] == 0
    assert check["triggered"] is capped


def test_disabled_returns_original_object_without_inspecting_inputs():
    rewards = [float("nan"), -0.0, 0.0]
    adjusted, metrics = loopguard_rewards(None, None, rewards)
    assert adjusted is rewards
    assert metrics == {}


@pytest.mark.parametrize("bad", [list(range(768)), [8] * 16])
def test_cap_or_repetition_uses_original_minimum(bad):
    adjusted, metrics = loopguard_rewards(
        ["prompt_a_0_0", "prompt_a_1_0", "prompt_a_2_0"],
        [bad, [1, 2], [3, 4]],
        [0.9, -0.25, 0.5],
        enabled=True,
    )
    assert adjusted == [-0.25, -0.25, 0.5]
    assert metrics["loopguard/penalized_samples"] == 1
    assert metrics["loopguard/all_triggered_groups"] == 0


def test_minimum_includes_penalized_sample_and_all_triggered_group():
    adjusted, metrics = loopguard_rewards(
        ["prompt_0_0", "prompt_1_0", "prompt_2_0"],
        [[8] * 16, list(range(768)), [9] * 16],
        [0.9, -0.75, 0.5],
        enabled=True,
    )
    assert adjusted == [-0.75] * 3
    assert metrics["loopguard/penalized_samples"] == 3
    assert metrics["loopguard/all_triggered_groups"] == 1


def test_no_trigger_keeps_original_rewards_including_signed_zero():
    rewards = [-0.0, 0.5]
    adjusted, metrics = loopguard_rewards(["p_0_0", "p_1_0"], [[1] * 6, list(range(767))], rewards, enabled=True)
    assert adjusted is rewards
    assert metrics["loopguard/penalized_samples"] == 0


def test_noncontiguous_groups_multisegment_and_padding():
    adjusted, metrics = loopguard_rewards(
        ["p_uid_0_0", "other_0_0", "p_uid_1_0", "p_uid_0_1", "other_1_0", "p_uid_0_0"],
        [[1], [1] * 7, [1], list(range(768)), [1], [1]],
        [0.7, 0.9, 0.2, 0.7, -0.5, 0.7],
        enabled=True,
        padding=[False] * 5 + [True],
    )
    assert adjusted == [0.2, -0.5, 0.2, 0.2, -0.5, 0.2]
    assert metrics["loopguard/samples"] == 4
    assert metrics["loopguard/capped_segments"] == 1
    assert metrics["loopguard/repeated_segments"] == 1


def test_no_ngrams_or_length_checks_cross_segment_boundaries():
    rewards = [0.7, 0.7, 0.2]
    adjusted, metrics = loopguard_rewards(
        ["p_0_0", "p_0_1", "p_1_0"],
        [list(range(500)), list(range(500)), [1]],
        rewards,
        enabled=True,
    )
    assert adjusted is rewards
    assert metrics["loopguard/penalized_samples"] == 0


@pytest.mark.parametrize("rewards", [[0.5, 0.4], [float("nan"), float("nan")]])
def test_rejects_non_outcome_or_nonfinite_rewards(rewards):
    with pytest.raises(ValueError, match="requires"):
        loopguard_rewards(["p_0_0", "p_0_1"], [[1], [1]], rewards, enabled=True)


@pytest.fixture
def trainer_runtime():
    """执行完整 recipe mixin，用内存 TQ 隔离 Ray/GPU runtime。"""
    path = PHIMM / "agentic/trainer.py"
    mixin = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    queue = SimpleNamespace(kv_batch_get=Mock(), kv_batch_put=Mock())
    namespace = {"tq": queue, "torch": torch, "loopguard_rewards": loopguard_rewards}
    exec(compile(ast.Module(body=[mixin], type_ignores=[]), str(path), "exec"), namespace)

    class Parent:
        def _compute_advantage(self, batch, metrics):
            self.parent_calls.append((batch, metrics))
            if hasattr(self, "before_parent"):
                self.before_parent()
            return self.parent_result

    trainer_class = type("TestASRTrainer", (namespace["ASRTrainerMixin"], Parent), {})
    trainer = trainer_class()
    trainer.config = OmegaConf.create({"asr": {"loopguard": {"enable": False}}})
    trainer.parent_calls = []
    trainer.parent_result = object()
    return trainer, queue


@pytest.mark.parametrize("asr", [{}, {"loopguard": {"enable": False}}])
def test_disabled_trainer_delegates_identically_without_queue_access(trainer_runtime, asr):
    trainer, queue = trainer_runtime
    trainer.config = OmegaConf.create({"asr": asr})
    scores = torch.tensor([-0.0, 0.0, 0.1, float("nan")], dtype=torch.float64)
    batch = SimpleNamespace(scores=scores)
    metrics = {"existing": -0.0}
    before = scores.view(torch.int64).clone()
    assert trainer._compute_advantage(batch, metrics) is trainer.parent_result
    assert torch.equal(before, scores.view(torch.int64))
    assert trainer.parent_calls == [(batch, metrics)]
    queue.kv_batch_get.assert_not_called()
    queue.kv_batch_put.assert_not_called()
    assert metrics == {"existing": -0.0}


@pytest.mark.parametrize("bad", [list(range(768)), [8] * 16, [1, 2]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trainer_writes_only_terminal_rewards_before_parent(trainer_runtime, bad, dtype):
    trainer, queue = trainer_runtime
    trainer.config.asr.loopguard.enable = True
    responses = [bad, [3, 4, 5]]
    scores = [torch.zeros(len(tokens), dtype=dtype) for tokens in responses]
    scores[0][-1], scores[1][-1] = 0.75, -0.25
    fields = TensorDict(
        {
            "responses": torch.nested.as_nested_tensor(
                [torch.tensor(tokens) for tokens in responses], layout=torch.jagged
            ),
            "rm_scores": torch.nested.as_nested_tensor(scores, layout=torch.jagged),
            "reward_baselines": torch.tensor([0.3, 0.3]),
            "response_mask": torch.nested.as_nested_tensor(
                [torch.ones_like(row) for row in scores], layout=torch.jagged
            ),
        },
        batch_size=2,
    )
    reward_extra_info = {"score": [0.75, -0.25], "word": [0.6, 0.5], "fmt": [1, 1]}
    fields.set_non_tensor("reward_extra_info", reward_extra_info)
    preserved_info = copy.deepcopy(reward_extra_info)
    original_rows = [row.clone() for row in fields["rm_scores"].unbind()]
    queue.kv_batch_get.return_value = fields
    batch = SimpleNamespace(keys=["p_0_0", "p_1_0"], tags=[{}, {}], partition_id="train")
    metrics = {"existing": 3}
    parent_scores = []
    trainer.before_parent = lambda: parent_scores.append(fields["rm_scores"][0][-1].item())
    assert trainer._compute_advantage(batch, metrics) is trainer.parent_result
    if response_loop_metrics(bad)["triggered"]:
        queue.kv_batch_put.assert_called_once()
        written = queue.kv_batch_put.call_args.kwargs["fields"]
        assert set(written.keys()) == {"rm_scores"}
        assert written["rm_scores"][0][-1].item() == -0.25
        assert written["rm_scores"].dtype == dtype
        assert torch.equal(written["rm_scores"][0][:-1], original_rows[0][:-1])
        assert torch.equal(written["rm_scores"][1], original_rows[1])
    else:
        queue.kv_batch_put.assert_not_called()
        for before, after in zip(original_rows, fields["rm_scores"].unbind(), strict=True):
            assert torch.equal(before.view(torch.int32), after.view(torch.int32))
    assert torch.equal(fields["reward_baselines"], torch.tensor([0.3, 0.3]))
    assert fields.get_non_tensor("reward_extra_info") == preserved_info
    assert all(torch.equal(row, torch.ones_like(row)) for row in fields["response_mask"].unbind())
    assert parent_scores == ([-0.25] if response_loop_metrics(bad)["triggered"] else [0.75])
    assert trainer.parent_calls == [(batch, metrics)]
    assert metrics["existing"] == 3


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("trigger", ["eos_cap", "masked_repetition", "zero_loss_mask"])
def test_in_memory_tq_rewards_feed_real_grpo_with_masks_and_independent_padding(trainer_runtime, enabled, trigger):
    """内存 TQ/父类衔接与真实 GRPO 核心集成，不启动分布式 trainer。"""
    trainer, queue = trainer_runtime
    trainer.config.asr.loopguard.enable = enabled
    eos_token_id = 100000
    generated_ids = list(range(767)) if trigger != "masked_repetition" else [42] * 16
    responses = [[*generated_ids, eos_token_id], [3, eos_token_id], [4, eos_token_id], [9] * 16]
    score_rows = [torch.zeros(len(tokens)) for tokens in responses]
    for row, reward in zip(score_rows, [0.75, -0.25, 0.5, -99.0], strict=True):
        row[-1] = reward
    mask_rows = [torch.ones_like(row) for row in score_rows]
    mask_rows[0][:-1] = 0
    if trigger == "zero_loss_mask":
        mask_rows[0][-1] = 0
    fields = TensorDict(
        {
            "responses": torch.nested.as_nested_tensor(
                [torch.tensor(tokens) for tokens in responses], layout=torch.jagged
            ),
            "rm_scores": torch.nested.as_nested_tensor(score_rows, layout=torch.jagged),
            "response_mask": torch.nested.as_nested_tensor(mask_rows, layout=torch.jagged),
            "reward_baselines": torch.tensor([0.3, 0.3, 0.3, -99.0]),
        },
        batch_size=4,
    )
    originals = {name: [row.clone() for row in fields[name].unbind()] for name in fields.keys()}
    batch = SimpleNamespace(
        keys=["prompt_0_0", "prompt_1_0", "prompt_2_0", "synthetic_padding_0_0"],
        tags=[{}, {}, {}, {"is_padding": True}],
        partition_id="train",
    )
    queue.kv_batch_get.return_value = fields

    def persist_rewards(*, keys, partition_id, fields):
        assert keys == batch.keys
        assert partition_id == batch.partition_id
        queue.kv_batch_get.return_value.update(fields)

    queue.kv_batch_put.side_effect = persist_rewards
    parent_results = []

    def compute_parent_advantage():
        stored = queue.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores", "response_mask"]
        )
        padded_scores = torch.nn.utils.rnn.pad_sequence(list(stored["rm_scores"].unbind()), batch_first=True)
        padded_mask = torch.nn.utils.rnn.pad_sequence(list(stored["response_mask"].unbind()), batch_first=True)
        advantages, returns = compute_grpo_outcome_advantage(
            token_level_rewards=padded_scores,
            response_mask=padded_mask,
            index=["prompt", "prompt", "prompt", "synthetic_padding"],
        )
        parent_results.append((padded_scores.sum(-1), advantages, returns))

    trainer.before_parent = compute_parent_advantage
    compute_parent_advantage()
    original_advantages = parent_results.pop()[1].clone()
    metrics = {}
    assert trainer._compute_advantage(batch, metrics) is trainer.parent_result
    rewards, advantages, returns = parent_results.pop()
    torch.testing.assert_close(rewards, torch.tensor([-0.25 if enabled else 0.75, -0.25, 0.5, -99.0]))
    assert torch.equal(advantages, returns)
    for name in ("responses", "response_mask", "reward_baselines"):
        for original, current in zip(originals[name], fields[name].unbind(), strict=True):
            assert torch.equal(original, current)
    padded_mask = torch.nn.utils.rnn.pad_sequence(mask_rows, batch_first=True)
    assert torch.count_nonzero(advantages[padded_mask == 0]) == 0
    if enabled:
        expected = torch.tensor([-0.577349, -0.577349, 1.154698, -98.999901])
        torch.testing.assert_close(advantages, expected.unsqueeze(-1) * padded_mask)
        assert metrics["loopguard/groups"] == 1
        assert metrics["loopguard/samples"] == 3
        assert metrics["loopguard/penalized_samples"] == 1
        assert metrics["loopguard/capped_segments"] == (trigger != "masked_repetition")
        assert metrics["loopguard/repeated_segments"] == (trigger == "masked_repetition")
        queue.kv_batch_put.assert_called_once()
    else:
        assert torch.equal(advantages.view(torch.int32), original_advantages.view(torch.int32))
        assert metrics == {}
        queue.kv_batch_put.assert_not_called()
    assert trainer.parent_calls == [(batch, metrics)]


def test_loopguard_default_is_off_in_recipe():
    assert OmegaConf.load(PHIMM / "config/v2611_dev/base.yaml").asr.loopguard.enable is False


def test_counterfactual_rewards_fail_before_queue_access(trainer_runtime):
    trainer, queue = trainer_runtime
    trainer.config = OmegaConf.create({"asr": {"loopguard": {"enable": True}, "segment_cf": {"enable": True}}})
    with pytest.raises(ValueError, match="counterfactual"):
        trainer._compute_advantage(object(), {})
    queue.kv_batch_get.assert_not_called()
    queue.kv_batch_put.assert_not_called()
    assert trainer.parent_calls == []


def test_dense_rewards_fail_before_writing(trainer_runtime):
    trainer, queue = trainer_runtime
    trainer.config.asr.loopguard.enable = True
    queue.kv_batch_get.return_value = TensorDict(
        {"rm_scores": torch.nested.as_nested_tensor([torch.tensor([0.1, 0.2])], layout=torch.jagged)},
        batch_size=1,
    )
    batch = SimpleNamespace(keys=["p_0_0"], partition_id="train")
    with pytest.raises(ValueError, match="sparse terminal"):
        trainer._compute_advantage(batch, {})
    queue.kv_batch_put.assert_not_called()
    assert trainer.parent_calls == []
