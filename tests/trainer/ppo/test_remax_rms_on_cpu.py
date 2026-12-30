# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU unit tests for core ReMax per-group RMS scaling and min_segments isolation."""

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import (
    AdvantageEstimator,
    compute_remax_outcome_advantage,
    remax_norm_by_rms_enabled,
    remax_norm_min_segments,
    remax_rms_metrics,
    remax_rms_normalize,
)


def _v1_compute_advantage_for_multi_trajectories(monkeypatch):
    try:
        import transfer_queue  # noqa: F401
    except ImportError:
        fake_tq = SimpleNamespace(KVBatchMeta=SimpleNamespace)
        monkeypatch.setitem(sys.modules, "transfer_queue", fake_tq)
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories

    return compute_advantage_for_multi_trajectories


@pytest.fixture(autouse=True)
def _ensure_remax_registered(monkeypatch):
    # test_core_algos_on_cpu.py clears the global registry in tearDown; keep this file order-independent.
    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "remax", compute_remax_outcome_advantage)


def _make_proto(rewards_list, baselines_list, masks_list, uids):
    max_len = max(len(m) for m in masks_list)
    bs = len(masks_list)
    rewards = torch.zeros((bs, max_len), dtype=torch.float32)
    mask = torch.zeros((bs, max_len), dtype=torch.float32)
    for i, (r, m) in enumerate(zip(rewards_list, masks_list, strict=True)):
        mask[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
        if any(m):
            last_active = max(j for j, v in enumerate(m) if v > 0)
            rewards[i, last_active] = r
    baselines = torch.tensor(baselines_list, dtype=torch.float32)
    return DataProto.from_dict(
        tensors={"token_level_rewards": rewards, "reward_baselines": baselines, "response_mask": mask},
        non_tensors={"uid": np.array(uids, dtype=object)},
    )


def test_config_defaults_and_validation():
    cfg = AlgoConfig()
    assert cfg.remax_norm_by_rms is False
    assert cfg.remax_norm_min_segments == 1
    assert remax_norm_by_rms_enabled(None) is False
    assert remax_norm_min_segments(None) == 1

    for bad_bool in (1, 0, "true", None):
        with pytest.raises(ValueError, match="boolean"):
            remax_norm_by_rms_enabled({"remax_norm_by_rms": bad_bool})
    for bad_min in (0, -1, True, False, 1.5, "4", None):
        with pytest.raises(ValueError, match="integer >= 1"):
            remax_norm_min_segments({"remax_norm_min_segments": bad_min})


def test_default_off_matches_plain_remax_bitwise():
    torch.manual_seed(0)
    rewards = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.2, 0.0], [0.0, -0.3, 0.0]])
    baselines = torch.tensor([0.1, 0.1, 0.1])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    adv_none, ret_none = compute_remax_outcome_advantage(rewards, baselines, mask, config=None)
    adv_off, ret_off = compute_remax_outcome_advantage(
        rewards, baselines, mask, config=OmegaConf.create({"remax_norm_by_rms": False})
    )
    assert torch.equal(adv_none, adv_off)
    assert torch.equal(ret_none, ret_off)


def test_remax_rms_requires_index_and_remax_estimator(monkeypatch):
    compute_multi = _v1_compute_advantage_for_multi_trajectories(monkeypatch)
    rewards = torch.tensor([[0.0, 0.5], [0.0, -0.5]])
    baselines = torch.tensor([0.0, 0.0])
    mask = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    cfg = OmegaConf.create({"remax_norm_by_rms": True})
    with pytest.raises(ValueError, match="group index"):
        compute_remax_outcome_advantage(rewards, baselines, mask, config=cfg)

    data = _make_proto([0.5, -0.5], [0.0, 0.0], [[1, 1], [1, 1]], ["u", "u"])
    with pytest.raises(ValueError, match="adv_estimator=remax"):
        compute_multi(data, ["u_0_0", "u_1_0"], AdvantageEstimator.GRPO, config=cfg)


def test_remax_rms_preserves_sign_handles_leading_zero_mask_and_edge_groups():
    # Group a: two samples (+0.3, +0.1) with leading masked format tokens [0, 1, 1] -> sign preserved, mask==0 stays 0.
    # Group z: all-zero advantages -> 0.
    # Group s: nonzero singleton (+0.5) -> scaled by |0.5| + eps (sign preserved, NOT zeroed!).
    # Row e: empty mask (real row) -> untouched and excluded from group a stats.
    # Row u: index None (unapplied / below min_segments) -> untouched!
    rewards = [0.4, 0.2, 0.1, 0.1, 0.6, 0.9, 0.8]
    baselines = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3]
    masks = [[0, 1, 1], [0, 1, 0], [1, 1], [1, 1], [1, 1], [0, 0], [0, 1, 1]]
    index = np.array(["a_0", "a_0", "z_0", "z_0", "s_0", "a_0", None], dtype=object)

    proto = _make_proto(rewards, baselines, masks, ["u"] * 7)
    cfg = OmegaConf.create({"remax_norm_by_rms": True})
    adv, ret = compute_remax_outcome_advantage(
        proto.batch["token_level_rewards"],
        proto.batch["reward_baselines"],
        proto.batch["response_mask"],
        config=cfg,
        index=index,
    )
    rms_a = math.sqrt((0.3**2 + 0.1**2) / 2.0)
    assert adv[0, 0].item() == 0.0
    assert adv[0, 1].item() == pytest.approx(0.3 / (rms_a + 1e-6), rel=1e-5)
    assert adv[0, 2].item() == pytest.approx(0.3 / (rms_a + 1e-6), rel=1e-5)
    assert adv[1, 0].item() == 0.0
    assert adv[1, 1].item() == pytest.approx(0.1 / (rms_a + 1e-6), rel=1e-5)
    assert adv[1, 2].item() == 0.0
    # Zero RMS maps to 0; nonzero singleton keeps sign and scales to +0.5 / (0.5 + 1e-6)
    assert torch.all(adv[2] == 0.0) and torch.all(adv[3] == 0.0)
    assert adv[4, 0].item() == pytest.approx(0.5 / (0.5 + 1e-6), rel=1e-5)
    assert adv[4, 1].item() == pytest.approx(0.5 / (0.5 + 1e-6), rel=1e-5)
    # Empty mask stays 0
    assert torch.all(adv[5] == 0.0)
    # Unapplied (index=None) keeps raw ReMax advantage unchanged (bit-identical to remax_norm_by_rms=False)
    plain_adv, _ = compute_remax_outcome_advantage(
        proto.batch["token_level_rewards"],
        proto.batch["reward_baselines"],
        proto.batch["response_mask"],
        config=OmegaConf.create({"remax_norm_by_rms": False}),
    )
    assert torch.equal(adv[6], plain_adv[6])
    assert adv[6, 1].item() == pytest.approx(0.5) and adv[6, 2].item() == pytest.approx(0.5)

    # sign_kept_frac uses BEFORE-nonzero applied rows as denominator (catches erroneous zeroing or sign flips).
    metrics = remax_rms_metrics(plain_adv, adv, proto.batch["response_mask"], index)
    assert metrics["remax_rms/sign_kept_frac"] == 1.0
    zeroed = adv.clone()
    zeroed[4] = 0.0
    degraded_metrics = remax_rms_metrics(plain_adv, zeroed, proto.batch["response_mask"], index)
    assert degraded_metrics["remax_rms/sign_kept_frac"] == pytest.approx(2 / 3)


def test_multi_trajectory_min_segments_isolation_and_empty_trailing_segment(monkeypatch):
    compute_multi = _v1_compute_advantage_for_multi_trajectories(monkeypatch)
    # Prompt "short": K=2 segments (0, 1) -> below min_segments=4 -> untouched.
    # Prompt "long": K=4 segments (0..3), where trailing segment 3 has an ALL-ZERO mask on one session
    # (must STILL count toward K=4 so prompt "long" is NOT downgraded to K=3!).
    # Also includes a synthetic padding row with segment 9 for "short" (must NOT inflate short's K to 10!).
    batch_keys = [
        # short prompt (K=2 real segments)
        "short_0_0",
        "short_1_0",
        "short_0_1",
        "short_1_1",
        # synthetic padding row tagged is_padding=True with high segment index
        "short_0_9",
        # long prompt (K=4 real segments; seg 3 session 1 has all-zero mask)
        "long_0_0",
        "long_1_0",
        "long_0_1",
        "long_1_1",
        "long_0_2",
        "long_1_2",
        "long_0_3",
        "long_1_3",
    ]
    uids = [k.rsplit("_", 2)[0] for k in batch_keys]
    is_padding = [False] * 4 + [True] + [False] * 8
    rewards = [0.6, 0.2, 0.6, 0.2, 0.9, 0.02, -0.01, 0.04, -0.02, 0.03, 0.01, 0.05, 0.05]
    baselines = [0.1] * 5 + [0.0] * 8
    masks = [
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],  # padding row
        [0, 1, 1],
        [0, 1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
        [0, 0],  # empty-mask trailing real row
    ]
    proto = _make_proto(rewards, baselines, masks, uids)
    cfg = OmegaConf.create({"remax_norm_by_rms": True, "remax_norm_min_segments": 4})

    out = compute_multi(
        proto,
        batch_keys=batch_keys,
        adv_estimator=AdvantageEstimator.REMAX,
        config=cfg,
        is_padding=is_padding,
    )
    adv = out.batch["advantages"]
    # uid restored unchanged
    assert out.non_tensor_batch["uid"].tolist() == uids

    # Short prompt (rows 0..3) untouched: 0.6 - 0.1 = 0.5, 0.2 - 0.1 = 0.1
    assert adv[0, 0].item() == pytest.approx(0.5)
    assert adv[1, 0].item() == pytest.approx(0.1)
    assert adv[2, 0].item() == pytest.approx(0.5)
    assert adv[3, 0].item() == pytest.approx(0.1)
    # Synthetic padding row untouched: 0.9 - 0.1 = 0.8
    assert adv[4, 0].item() == pytest.approx(0.8)

    # Long prompt seg 0 (rows 5, 6): RMS of (0.02, -0.01)
    rms0 = math.sqrt((0.02**2 + 0.01**2) / 2.0)
    assert adv[5, 0].item() == 0.0  # leading masked token stays 0
    assert adv[5, 1].item() == pytest.approx(0.02 / (rms0 + 1e-6), rel=1e-5)
    assert adv[6, 1].item() == pytest.approx(-0.01 / (rms0 + 1e-6), rel=1e-5)

    # Long prompt seg 3: row 11 is a nonzero singleton (+0.05) -> sign preserved; row 12 has empty mask (0)
    assert adv[11, 0].item() == pytest.approx(0.05 / (0.05 + 1e-6), rel=1e-5)
    assert adv[11, 1].item() == pytest.approx(0.05 / (0.05 + 1e-6), rel=1e-5)
    assert torch.all(adv[12] == 0.0)

    metrics = out.meta_info["remax_rms_metrics"]
    # Real rows = 12 (excluding padding row 4); applied valid rows = 7 (rows 5..11; row 12 is empty mask)
    assert metrics["remax_rms/applied_frac"] == pytest.approx(7 / 12)
    assert metrics["remax_rms/unapplied_abs"] == pytest.approx((0.5 + 0.1 + 0.5 + 0.1) / 4)
    assert metrics["remax_rms/sign_kept_frac"] == 1.0
    assert metrics["remax_rms/singleton_group_frac"] == pytest.approx(1 / 4)
    assert metrics["remax_rms/rms_median"] > 0.0
    assert "remax_rms/abs_before" in metrics and "remax_rms/abs_after" in metrics


def test_metrics_all_unapplied_returns_applied_frac_zero():
    before = torch.tensor([[0.5, 0.5], [-0.3, -0.3]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    index = np.array([None, None], dtype=object)
    after = remax_rms_normalize(before, mask, index)
    assert torch.equal(before, after)
    m = remax_rms_metrics(before, after, mask, index, is_padding=[False, False])
    assert m["remax_rms/applied_frac"] == 0.0
    assert m["remax_rms/unapplied_abs"] == pytest.approx(0.4)
    assert "remax_rms/abs_before" not in m
