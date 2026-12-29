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
"""ReMax advantages scaled by the per-group RMS without mean subtraction (algorithm.remax_norm_by_rms)."""

import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.protocol import DataProto
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import (
    AdvantageEstimator,
    compute_remax_outcome_advantage,
    remax_norm_by_rms_enabled,
    remax_rms_metrics,
    remax_rms_normalize,
)
from verl.trainer.ppo.v1.utils import compute_advantage, compute_advantage_for_multi_trajectories


@pytest.fixture(autouse=True)
def remax_registered(monkeypatch):
    # test_core_algos_on_cpu.py clears the global registry in tearDown; keep this file order-independent.
    monkeypatch.setitem(core_algos.ADV_ESTIMATOR_REGISTRY, "remax", compute_remax_outcome_advantage)


ON = OmegaConf.create({"remax_norm_by_rms": True})
OFF = OmegaConf.create({"remax_norm_by_rms": False})


def make_rows(scalars, lengths=None, width=4):
    """Outcome rewards on the last active token; baselines 0 so each row's ReMax scalar equals its reward."""
    lengths = lengths or [3] * len(scalars)
    mask = torch.zeros(len(scalars), width, dtype=torch.long)
    rewards = torch.zeros(len(scalars), width)
    for i, (value, n) in enumerate(zip(scalars, lengths, strict=True)):
        mask[i, :n] = 1
        if n:
            rewards[i, n - 1] = value
    return rewards, mask, torch.zeros(len(scalars))


def scalar(adv, mask):
    return [(row[m > 0].mean().item() if m.any() else 0.0) for row, m in zip(adv, mask, strict=True)]


def expected(values):
    rms = math.sqrt(sum(v * v for v in values) / len(values))
    return [v / (rms + 1e-6) for v in values]


def test_flag_default_and_validation():
    assert remax_norm_by_rms_enabled(None) is False
    assert remax_norm_by_rms_enabled(AlgoConfig()) is False
    assert remax_norm_by_rms_enabled(OmegaConf.create({})) is False
    assert remax_norm_by_rms_enabled(ON) is True
    for bad in ["true", 1, 0, None]:
        with pytest.raises(ValueError, match="boolean"):
            remax_norm_by_rms_enabled(OmegaConf.create({"remax_norm_by_rms": bad}))


def test_default_off_is_unchanged():
    rewards, mask, base = make_rows([0.3, -0.1, 0.0, 0.7])
    base = torch.tensor([0.1, 0.2, -0.3, 0.0])
    ref_returns = (rewards * mask).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
    ref_adv = ref_returns - base.unsqueeze(-1) * mask
    index = np.array(["a"] * 4, dtype=object)
    for cfg in [None, AlgoConfig(), OFF]:
        adv, ret = compute_remax_outcome_advantage(rewards, base, mask, config=cfg, index=index)
        assert torch.equal(adv, ref_adv) and torch.equal(ret, ref_returns)


def test_core_rms_scales_without_centering_and_keeps_returns():
    values = [0.4, -0.2, 0.1, 0.0, -0.5, 0.3, 0.2, -0.1]
    rewards, mask, base = make_rows(values, lengths=[1, 2, 3, 4, 3, 2, 1, 4])
    adv, ret = compute_remax_outcome_advantage(rewards, base, mask, config=ON, index=np.array(["u"] * 8, dtype=object))
    want = expected(values)
    assert scalar(adv, mask) == pytest.approx(want, rel=1e-6)
    assert torch.all(adv[mask == 0] == 0)
    for row, m, w in zip(adv, mask, want, strict=True):  # constant across active tokens
        assert torch.allclose(row[m > 0], torch.full_like(row[m > 0], w), atol=1e-6)
    assert torch.equal(ret, (rewards * mask).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1]))
    got = torch.tensor(scalar(adv, mask), dtype=torch.float64)
    assert got.square().mean().sqrt().item() == pytest.approx(1.0, abs=1e-5)


def test_core_requires_index():
    rewards, mask, base = make_rows([0.1, 0.2])
    with pytest.raises(ValueError, match="group index"):
        compute_remax_outcome_advantage(rewards, base, mask, config=ON)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_all_same_sign_kept(sign):
    values = [sign * v for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]]
    rewards, mask, base = make_rows(values)
    adv, _ = compute_remax_outcome_advantage(rewards, base, mask, config=ON, index=np.array(["u"] * 8, dtype=object))
    got = scalar(adv, mask)
    assert all(math.copysign(1.0, g) == sign for g in got)
    assert got == pytest.approx(expected(values), rel=1e-6)


def test_single_zero_and_empty_rows():
    # group s has one valid row (+ one empty-mask row), group z is all zero, group g is normal.
    values = [0.5, 0.9, 0.0, 0.0, 0.2, -0.2]
    rewards, mask, base = make_rows(values, lengths=[2, 0, 2, 2, 2, 2])
    base[1] = 0.7  # nonzero baseline on an empty-mask row must not leak into stats or outputs
    index = np.array(["s", "s", "z", "z", "g", "g"], dtype=object)
    adv, _ = compute_remax_outcome_advantage(rewards, base, mask, config=ON, index=index)
    assert torch.isfinite(adv).all()
    assert torch.all(adv[0] == 0) and torch.all(adv[2:4] == 0)
    assert torch.equal(adv[1], torch.zeros(4))  # empty-mask row untouched (its advantage was already 0)
    assert scalar(adv[4:], mask[4:]) == pytest.approx(expected([0.2, -0.2]), rel=1e-6)


def test_empty_mask_rows_excluded_from_stats():
    adv = torch.tensor([[0.3, 0.3], [-0.1, -0.1], [9.0, 9.0]])
    mask = torch.tensor([[1, 1], [1, 0], [0, 0]])
    out = remax_rms_normalize(adv, mask, ["g", "g", "g"])
    assert scalar(out[:2], mask[:2]) == pytest.approx(expected([0.3, -0.1]), rel=1e-6)
    assert out[1, 1].item() == 0.0  # inactive token of a valid row is written as advantages * response_mask
    assert torch.equal(out[2], adv[2])


def multi_batch():
    """uid a: K=1 with 8 samples; uid b: K=3 with 8 sessions; plus two synthetic padding rows."""
    keys, uids, values, lengths = [], [], [], []
    rng = np.random.default_rng(0)
    for s in range(8):
        keys.append(f"a_{s}_0")
        uids.append("a")
        values.append(float(rng.normal()))
        lengths.append(3)
    for s in range(8):
        for seg in range(3):
            keys.append(f"b_{s}_{seg}")
            uids.append("b")
            values.append(float(rng.normal()) * (seg + 1))
            lengths.append(2 + seg % 2)
    for p in range(2):
        keys.append(f"padx_{p}_0")
        uids.append("padx")
        values.append(0.0)
        lengths.append(0)
    rewards, mask, base = make_rows(values, lengths)
    data = DataProto.from_dict(
        tensors={"token_level_rewards": rewards, "response_mask": mask, "reward_baselines": base},
        non_tensors={"uid": np.array(uids, dtype=object)},
    )
    return data, keys, values


def test_multi_trajectories_groups_by_uid_and_segment():
    data, keys, values = multi_batch()
    out = compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=AdvantageEstimator.REMAX, num_repeat=8, config=ON
    )
    got = scalar(out.batch["advantages"], out.batch["response_mask"])
    assert got[:8] == pytest.approx(expected(values[:8]), rel=1e-6)
    for seg in range(3):
        rows = [8 + 3 * s + seg for s in range(8)]
        assert [got[r] for r in rows] == pytest.approx(expected([values[r] for r in rows]), rel=1e-6)
    assert torch.all(out.batch["advantages"][-2:] == 0)
    assert list(out.non_tensor_batch["uid"]) == ["a"] * 8 + ["b"] * 24 + ["padx"] * 2  # uid restored
    m = out.meta_info["remax_rms_metrics"]
    assert m["remax_rms/group_size_min"] == m["remax_rms/group_size_max"] == 8.0
    assert m["remax_rms/sign_kept_frac"] == 1.0
    assert m["remax_rms/zero_rms_group_frac"] == 0.0
    assert m["remax_rms/abs_before"] == pytest.approx(np.mean(np.abs(values[:32])), rel=1e-6)


def test_multi_trajectories_default_off_matches_compute_advantage():
    data, keys, _ = multi_batch()
    ref = compute_advantage(
        DataProto.from_single_dict({**data.batch, **data.non_tensor_batch}), AdvantageEstimator.REMAX
    )
    for cfg in [None, AlgoConfig(adv_estimator="remax"), OFF]:
        data, keys, _ = multi_batch()
        out = compute_advantage_for_multi_trajectories(
            data, batch_keys=keys, adv_estimator=AdvantageEstimator.REMAX, config=cfg
        )
        assert torch.equal(out.batch["advantages"], ref.batch["advantages"])
        assert "remax_rms_metrics" not in out.meta_info


def test_multi_trajectories_fail_closed():
    data, keys, _ = multi_batch()
    with pytest.raises(ValueError, match="adv_estimator=remax"):
        compute_advantage_for_multi_trajectories(
            data, batch_keys=keys, adv_estimator=AdvantageEstimator.GRPO, config=ON
        )
    bad = list(keys)
    bad[0] = "zz_0_0"
    with pytest.raises(ValueError, match="does not match uid"):
        compute_advantage_for_multi_trajectories(
            data, batch_keys=bad, adv_estimator=AdvantageEstimator.REMAX, config=ON
        )
    assert list(data.non_tensor_batch["uid"])[:1] == ["a"]


def test_masked_prefix_tokens_are_zeroed():
    # Prefix tokens with response_mask 0 carry the ReMax return; valid rows are written as adv * mask.
    rewards = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, -0.2]])
    mask = torch.tensor([[0, 1, 1], [0, 0, 1]])
    adv, ret = compute_remax_outcome_advantage(
        rewards, torch.zeros(2), mask, config=ON, index=np.array(["g", "g"], dtype=object)
    )
    assert ret[0, 0].item() == pytest.approx(0.4)  # returns untouched
    assert adv[0, 0].item() == 0.0 and adv[1, :2].tolist() == [0.0, 0.0]
    assert scalar(adv, mask) == pytest.approx(expected([0.4, -0.2]), rel=1e-6)


@pytest.mark.parametrize("values", [[1e-6, -1e-6, 2e-6, -2e-6], [40000.0, -40000.0, 30000.0, 20000.0]])
def test_float16_small_and_large_values_stay_finite(values):
    adv = torch.tensor(values, dtype=torch.float16).unsqueeze(-1).repeat(1, 4)
    mask = torch.ones(4, 4, dtype=torch.long)
    out = remax_rms_normalize(adv, mask, ["g"] * 4)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    want = expected([float(v) for v in adv[:, 0].double()])
    assert out[:, 0].double().tolist() == pytest.approx(want, rel=2e-3, abs=2e-3)
    m = remax_rms_metrics(adv, out, mask, ["g"] * 4)
    assert m["remax_rms/sign_kept_frac"] == 1.0 and m["remax_rms/zero_rms_group_frac"] == 0.0


def test_metrics_empty_singleton_and_zero_groups():
    mask = torch.zeros(2, 3, dtype=torch.long)
    assert remax_rms_metrics(torch.ones(2, 3), torch.ones(2, 3), mask, ["a", "b"]) == {}
    before = torch.tensor([[0.5], [0.0], [0.0], [0.3], [-0.3]])
    mask = torch.ones(5, 1, dtype=torch.long)
    index = ["s", "z", "z", "g", "g"]
    after = remax_rms_normalize(before, mask, index)
    assert after[:3].abs().sum().item() == 0.0
    m = remax_rms_metrics(before, after, mask, index)
    assert m["remax_rms/zero_rms_group_frac"] == pytest.approx(1 / 3)  # only group z has RMS 0
    assert m["remax_rms/singleton_group_frac"] == pytest.approx(1 / 3)  # group s (nonzero RMS, one row)
    assert m["remax_rms/group_size_min"] == 1.0 and m["remax_rms/group_size_max"] == 2.0
    assert m["remax_rms/sign_kept_frac"] == 1.0


def test_multi_trajectories_k2_shuffled_order():
    rng = np.random.default_rng(1)
    entries = [(f"c_{s}_{seg}", "c", float(rng.normal()) * (seg + 1)) for s in range(8) for seg in range(2)]
    order = rng.permutation(len(entries))
    keys = [entries[i][0] for i in order]
    values = [entries[i][2] for i in order]
    rewards, mask, base = make_rows(values)
    data = DataProto.from_dict(
        tensors={"token_level_rewards": rewards, "response_mask": mask, "reward_baselines": base},
        non_tensors={"uid": np.array(["c"] * len(keys), dtype=object)},
    )
    out = compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=AdvantageEstimator.REMAX, num_repeat=8, config=ON
    )
    got = scalar(out.batch["advantages"], out.batch["response_mask"])
    for seg in range(2):
        rows = [i for i, key in enumerate(keys) if key.endswith(f"_{seg}")]
        assert len(rows) == 8
        assert [got[r] for r in rows] == pytest.approx(expected([values[r] for r in rows]), rel=1e-6)
    assert out.meta_info["remax_rms_metrics"]["remax_rms/group_size_min"] == 8.0


def test_multi_trajectories_missing_key_or_uid_fails_closed():
    data, keys, _ = multi_batch()
    with pytest.raises(ValueError):  # one key short
        compute_advantage_for_multi_trajectories(
            data, batch_keys=keys[:-1], adv_estimator=AdvantageEstimator.REMAX, config=ON
        )
    with pytest.raises(ValueError):  # key without session/segment fields
        compute_advantage_for_multi_trajectories(
            data, batch_keys=["a"] + keys[1:], adv_estimator=AdvantageEstimator.REMAX, config=ON
        )
    data.non_tensor_batch.pop("uid")
    with pytest.raises(KeyError):
        compute_advantage_for_multi_trajectories(
            data, batch_keys=keys, adv_estimator=AdvantageEstimator.REMAX, config=ON
        )
