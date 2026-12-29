# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.v1.utils import compute_advantage, compute_advantage_for_multi_trajectories
from verl.utils.config import validate_config


@pytest.fixture
def batch_data() -> DataProto:
    tensors = {
        "token_level_rewards": torch.tensor(
            [
                [100, 0, 0, 0],
                [1, 2, 3, 4],
                [200, 200, 0, 0],
                [150, 0, 0, 150],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
            ],
            dtype=torch.float32,
        ),
        "response_mask": torch.tensor(
            [
                [1, 0, 0, 0],
                [1, 1, 1, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 1, 0, 1],
                [0, 0, 0, 0],
            ],
            dtype=torch.long,
        ),
    }
    non_tensors = {
        "uid": np.array(["prompt_a"] * 6, dtype=object),
    }
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)


def test_compute_advantage_for_single_trajectory(batch_data: DataProto):
    result = compute_advantage_for_multi_trajectories(
        data=batch_data,
        batch_keys=[f"prompt_a_{i}_0" for i in range(len(batch_data))],
        adv_estimator=AdvantageEstimator.GRPO,
    )
    expected = compute_advantage(
        batch_data,
        adv_estimator=AdvantageEstimator.GRPO,
    )
    assert torch.equal(result.batch["advantages"], expected.batch["advantages"])
    assert torch.equal(result.batch["returns"], expected.batch["returns"])


def test_compute_advantage_for_multi_trajectories(batch_data: DataProto):
    result = compute_advantage_for_multi_trajectories(
        data=batch_data,
        batch_keys=["prompt_a_0_0", "prompt_a_0_1", "prompt_a_2_0", "prompt_a_2_1", "prompt_a_3_0", "prompt_a_4_0"],
        adv_estimator=AdvantageEstimator.GRPO,
    )
    expected = compute_advantage(
        batch_data.select_idxs([1, 3, 4, 5]),
        adv_estimator=AdvantageEstimator.GRPO,
    )
    gather_row_indices = [0, 0, 1, 1, 2, 3]
    gather_col_indices = [0, 0, 1, 1, 0, 0]
    adv_expected = (
        expected.batch["advantages"][gather_row_indices, gather_col_indices].unsqueeze(-1)
        * result.batch["response_mask"]
    )
    assert torch.equal(result.batch["advantages"], adv_expected)
    assert torch.equal(result.batch["returns"], adv_expected)


@pytest.mark.parametrize("norm_adv_by_std", [False, True])
@pytest.mark.parametrize(
    "estimator,config",
    [
        (estimator, config)
        for estimator in (AdvantageEstimator.REMAX, AdvantageEstimator.GRPO, AdvantageEstimator.GAE)
        for config in (None, {}, {"adv_baseline_override": None})
        if estimator != AdvantageEstimator.GAE or config is not None
    ],
)
def test_baseline_override_disabled_bitwise(batch_data, estimator, config, norm_adv_by_std):
    def make_data():
        return DataProto.from_dict(
            tensors={
                **{field: values.clone() for field, values in batch_data.batch.items()},
                "reward_baselines": torch.tensor([0.125, -0.25, 0.5, 1.0, -0.5, 2.0]),
                "values": torch.arange(24, dtype=torch.float32).reshape(6, 4) / 8,
            },
            non_tensors={"uid": batch_data.non_tensor_batch["uid"].copy()},
        )

    config = OmegaConf.create(config) if config is not None else None
    expected_data = make_data()
    if estimator == AdvantageEstimator.GRPO:
        expected_data = expected_data.select_idxs([1, 3, 4, 5])
    expected = compute_advantage(
        expected_data,
        adv_estimator=estimator,
        gamma=0.9,
        lam=0.8,
        norm_adv_by_std_in_grpo=norm_adv_by_std,
        config=config,
    )
    result = compute_advantage_for_multi_trajectories(
        make_data(),
        batch_keys=["prompt_a_0_0", "prompt_a_0_1", "prompt_a_2_0", "prompt_a_2_1", "prompt_a_3_0", "prompt_a_4_0"],
        adv_estimator=estimator,
        gamma=0.9,
        lam=0.8,
        norm_adv_by_std_in_grpo=norm_adv_by_std,
        config=config,
    )
    for field in ("advantages", "returns"):
        expected_values = expected.batch[field]
        if estimator == AdvantageEstimator.GRPO:
            expected_values = expected_values[[0, 0, 1, 1, 2, 3], [0, 0, 1, 1, 0, 0]].unsqueeze(-1)
            expected_values = expected_values * batch_data.batch["response_mask"]
        assert torch.equal(result.batch[field], expected_values)


def test_remax_group_mean_parent_groups_and_segment_broadcast():
    parents, keys, rewards, masks = [], [], [], []
    for parent, segments, offset in (("org_parent", 1, 0.0), ("sc23_parent", 3, 32.0)):
        for session in range(16):
            for segment in range(segments):
                parents.append(parent)
                keys.append(f"{parent}_{session}_{segment}")
                rewards.append([0.0, offset + session, 0.0])
                masks.append([0, 1, 0] if segment == 1 else [1, 1, 0])
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor(rewards),
            "response_mask": torch.tensor(masks),
            "reward_baselines": torch.full((len(keys),), 999.0),
        },
        non_tensors={"uid": np.array(parents, dtype=object)},
    )
    result = compute_advantage_for_multi_trajectories(
        data,
        batch_keys=keys,
        adv_estimator=AdvantageEstimator.REMAX,
        norm_adv_by_std_in_grpo=True,
        config=OmegaConf.create({"adv_baseline_override": "group_mean"}),
    )
    expected_scores = [float(key.rsplit("_", 2)[1]) - 7.5 for key in keys]
    expected = torch.tensor(expected_scores).unsqueeze(-1) * torch.tensor(masks)
    assert torch.equal(result.batch["advantages"], expected)
    assert torch.equal(result.batch["returns"], expected)
    assert torch.equal(result.batch["token_level_rewards"], torch.tensor(rewards))
    assert torch.equal(result.batch["reward_baselines"], torch.full((len(keys),), 999.0))


@pytest.mark.parametrize("tis_enabled", [False, True])
@pytest.mark.parametrize("shuffle_rows", [False, True])
def test_remax_group_mean_zero_mask_final_segment_uses_unmasked_final_reward(tis_enabled, shuffle_rows):
    keys = ["parent_0_0", "parent_0_1", "parent_1_0", "parent_1_1", "other_0_0"]
    rewards = torch.tensor([[100.0, 0.0], [1.0, 2.0], [-100.0, 0.0], [2.0, 5.0], [9.0, 0.0]])
    masks = torch.tensor([[1, 1], [0, 0], [0, 1], [1, 0], [1, 1]])
    weights = torch.tensor([[0.5, 2.0], [0.0, 0.0], [0.0, 0.75], [5.0, 0.0], [1.0, 1.0]])
    tensors = {
        "token_level_rewards": rewards,
        "response_mask": masks,
        "old_log_probs": torch.log(torch.tensor([[0.5, 2.0], [1.0, 1.0], [1.0, 0.75], [8.0, 1.0], [1.0, 1.0]])),
        "rollout_log_probs": torch.zeros_like(rewards),
    }
    data = DataProto.from_dict(
        tensors=tensors,
        non_tensors={"uid": np.array(["parent"] * 4 + ["other"], dtype=object)},
    )
    data, _ = compute_rollout_correction_and_add_to_batch(
        data,
        OmegaConf.create({"rollout_is": "token" if tis_enabled else None, "rollout_is_threshold": 5.0}),
    )
    expected = torch.tensor([-2.0, -2.0, 2.0, 2.0, 0.0]).unsqueeze(-1) * masks
    order = [3, 0, 4, 1, 2] if shuffle_rows else list(range(len(keys)))
    result = compute_advantage_for_multi_trajectories(
        data.select_idxs(order),
        batch_keys=[keys[row] for row in order],
        adv_estimator=AdvantageEstimator.REMAX,
        config=OmegaConf.create({"adv_baseline_override": "group_mean"}),
    )
    for field in ("advantages", "returns"):
        assert torch.equal(result.batch[field], expected[order])
    assert torch.equal(result.batch["token_level_rewards"], rewards[order])
    assert torch.equal(result.batch["response_mask"], masks[order])
    if tis_enabled:
        assert torch.equal(result.batch["rollout_is_weights"], weights[order])
        assert torch.equal(result.batch["advantages"] * weights[order], (expected * weights)[order])


def test_group_mean_config_is_opt_in_without_recipe_dependencies():
    repository = Path(__file__).resolve().parents[2]
    config_dir = repository / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        baseline = compose(config_name="ppo_trainer")
        candidate = compose(
            config_name="ppo_trainer",
            overrides=["algorithm.adv_estimator=remax", "algorithm.adv_baseline_override=group_mean"],
        )

    assert baseline.algorithm.adv_baseline_override is None
    assert candidate.algorithm.adv_estimator == "remax"
    assert candidate.algorithm == OmegaConf.merge(
        baseline.algorithm, {"adv_estimator": "remax", "adv_baseline_override": "group_mean"}
    )
    for generated_config in config_dir.glob("_generated_ppo*_trainer.yaml"):
        assert OmegaConf.load(generated_config).algorithm.adv_baseline_override is None


@pytest.mark.parametrize("use_v1", [False, True])
@pytest.mark.parametrize("estimator", ["remax", "grpo", "gae"])
@pytest.mark.parametrize("override", [None, "group_mean", "invalid"])
def test_validate_config_baseline_override_fails_closed(use_v1, estimator, override):
    config_dir = Path(__file__).resolve().parents[2] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                f"trainer.use_v1={str(use_v1).lower()}",
                f"algorithm.adv_estimator={estimator}",
                f"algorithm.adv_baseline_override={override if override is not None else 'null'}",
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
            ],
        )

    if override is None or (override == "group_mean" and use_v1 and estimator == "remax"):
        validate_config(config, use_reference_policy=False, use_critic=False)
    else:
        with pytest.raises(ValueError, match="adv_baseline_override"):
            validate_config(config, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize("scores", [[2.0], [2.0, 2.0, 2.0]])
def test_remax_group_mean_constant_or_singleton_zero(scores):
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor(scores).unsqueeze(-1),
            "response_mask": torch.ones((len(scores), 1), dtype=torch.long),
        },
        non_tensors={"uid": np.array(["parent"] * len(scores), dtype=object)},
    )
    result = compute_advantage_for_multi_trajectories(
        data,
        batch_keys=[f"parent_{session}_0" for session in range(len(scores))],
        adv_estimator=AdvantageEstimator.REMAX,
        config=OmegaConf.create({"adv_baseline_override": "group_mean"}),
    )
    assert torch.count_nonzero(result.batch["advantages"]) == 0


@pytest.mark.parametrize("estimator,override", [("grpo", "group_mean"), ("remax", "invalid")])
def test_baseline_override_fails_closed(batch_data, estimator, override):
    with pytest.raises(ValueError):
        compute_advantage_for_multi_trajectories(
            batch_data,
            batch_keys=[f"parent_{session}_0" for session in range(len(batch_data))],
            adv_estimator=estimator,
            config=OmegaConf.create({"adv_baseline_override": override}),
        )


@pytest.mark.parametrize("estimator", ["remax", "grpo", "gae"])
@pytest.mark.parametrize("override", ["group_mean", "invalid"])
def test_legacy_compute_advantage_rejects_baseline_override(batch_data, estimator, override):
    with pytest.raises(ValueError, match="adv_baseline_override"):
        compute_advantage(
            batch_data,
            adv_estimator=estimator,
            config=OmegaConf.create({"adv_baseline_override": override}),
        )
    assert "advantages" not in batch_data.batch
    assert "returns" not in batch_data.batch


@pytest.mark.parametrize("override", [None, "group_mean"])
def test_one_step_off_legacy_advantage_with_inherited_use_v1(override):
    from types import SimpleNamespace

    from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer

    config_dir = Path(__file__).resolve().parents[2] / "verl/experimental/one_step_off_policy/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="one_step_off_ppo_trainer",
            overrides=[
                "algorithm.adv_estimator=remax",
                f"algorithm.adv_baseline_override={override if override is not None else 'null'}",
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
            ],
        )
    assert config.trainer.use_v1 is True
    validate_config(config, use_reference_policy=False, use_critic=False)
    rewards = torch.tensor([[1.0], [3.0]])
    batch = DataProto.from_dict(
        tensors={"response_mask": torch.ones_like(rewards), "reward_baselines": torch.zeros(2)},
        non_tensors={"uid": np.array(["prompt_a", "prompt_a"], dtype=object)},
    )
    trainer = SimpleNamespace(
        config=config, metrics={}, timing_raw={}, reward_tensor=rewards, reward_extra_infos_dict={}
    )
    if override is None:
        result = SeparateRayPPOTrainer._fit_compute_advantage(trainer, batch)
        assert torch.equal(result.batch["advantages"], rewards)
        assert torch.equal(result.batch["returns"], rewards)
    else:
        with pytest.raises(ValueError, match="adv_baseline_override"):
            SeparateRayPPOTrainer._fit_compute_advantage(trainer, batch)
        assert "advantages" not in batch.batch
        assert "returns" not in batch.batch
