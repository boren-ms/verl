"""600 s RL v2: valid-only group advantages, masking of invalid samples, TIS and the v2 recipe."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from vibevoice_asr.moss.rl_adv import AdvantageConfig, valid_group_advantages

CONFIG = AdvantageConfig(mode="valid_group", std_floor=0.005, min_valid=2)


def run(groups, greedy_bad=()):
    uids, scores, valid, greedy_valid = [], [], [], []
    for uid, samples in groups.items():
        for score, ok in samples:
            uids.append(uid)
            scores.append(score)
            valid.append(ok)
            greedy_valid.append(uid not in greedy_bad)
    return valid_group_advantages(uids, scores, valid, greedy_valid, CONFIG)


def test_std_uses_valid_samples_only():
    # The invalid sample's very negative score must not enter the mean or the std.
    adv, keep, stats = run({"a": [(0.10, True), (0.20, True), (0.30, True), (-1.5, False)]})
    good = np.array([0.10, 0.20, 0.30])
    np.testing.assert_allclose(adv[:3], (good - good.mean()) / good.std())
    assert adv[3] == 0 and keep.tolist() == [True, True, True, False]
    assert stats["moss_v2/valid_std/mean"] == pytest.approx(good.std())
    assert stats["moss_v2/invalid_frac"] == 0.25 and stats["moss_v2/skipped_group_frac"] == 0


def test_std_floor_and_hit_fraction():
    # std 0.0025 < floor 0.005: the advantage is divided by the floor, not blown up to +-1.
    adv, keep, stats = run({"a": [(0.0, True), (0.005, True)], "b": [(0.0, True), (0.2, True)]})
    np.testing.assert_allclose(adv[:2], [-0.5, 0.5])
    np.testing.assert_allclose(adv[2:], [-1.0, 1.0])
    assert keep.all() and stats["moss_v2/floor_hit_frac"] == 0.5


@pytest.mark.parametrize(
    ("samples", "greedy_bad", "reason"),
    [
        ([(0.1, False), (0.2, False)], (), "too_few_valid"),
        ([(0.1, True), (0.2, False), (0.3, False)], (), "too_few_valid"),
        ([(0.3, True), (0.3, True), (-1.0, False)], (), "zero_std"),
        ([(0.1, True), (0.2, True)], ("a",), "greedy_invalid"),
    ],
)
def test_skipped_groups_are_fully_masked(samples, greedy_bad, reason):
    adv, keep, stats = run({"a": samples, "b": [(0.0, True), (0.1, True)]}, greedy_bad)
    n = len(samples)
    assert not keep[:n].any() and (adv[:n] == 0).all()
    assert keep[n:].all()
    assert stats["moss_v2/skipped_group_frac"] == 0.5 and stats[f"moss_v2/skipped_{reason}_frac"] == 0.5


def test_rejects_unknown_mode_and_bad_floor():
    with pytest.raises(ValueError):
        AdvantageConfig(mode="grpo")
    with pytest.raises(ValueError):
        AdvantageConfig(mode="valid_group", std_floor=0)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("mask_invalid", [True, False])
def test_independent_normalization_and_invalid_mask(normalize, mask_invalid):
    scores = np.array([0.1, 0.2, 0.3, -1.5])
    selected = np.array([True, True, True, not mask_invalid])
    config = replace(CONFIG, normalize=normalize, mask_invalid=mask_invalid)
    advantages, keep, stats = valid_group_advantages(
        ["group"] * 4,
        scores.tolist(),
        [True, True, True, False],
        [True] * 4,
        config,
        greedy_scores=[0.05] * 4,
    )
    expected = np.zeros(4)
    expected[selected] = (
        (scores[selected] - scores[selected].mean()) / max(scores[selected].std(), config.std_floor)
        if normalize
        else scores[selected] - 0.05
    )
    np.testing.assert_array_equal(advantages, expected)
    np.testing.assert_array_equal(keep, selected)
    assert stats["moss_v2/invalid_frac"] == 0.25
    assert stats["moss_v2/adv_abs/mean"] == np.abs(expected[selected]).mean()


def test_default_switches_preserve_v2_arrays_and_statistics_bitwise():
    fixture = json.loads((Path(__file__).parent / "fixtures/moss_rl_adv_ccc95aac5.json").read_text())
    assert fixture["base_commit"] == "ccc95aac5c3573dcaf2c35b1cfda8adcaaad55a0"
    for case in fixture["cases"]:
        advantages, keep, statistics = valid_group_advantages(**case["inputs"], config=CONFIG)
        assert [float(value).hex() for value in advantages] == case["advantages_hex"]
        assert keep.tolist() == case["keep"]
        assert {key: float(value).hex() for key, value in statistics.items()} == case["statistics_hex"]


@pytest.mark.parametrize(
    ("scores", "valid", "greedy_valid", "reason"),
    [
        ([0.1, -1.5], [True, False], [True, True], "too_few_valid"),
        ([0.2, 0.2, -1.5], [True, True, False], [True] * 3, "zero_std"),
        ([0.1, 0.2], [True, True], [False, False], "greedy_invalid"),
    ],
)
def test_remax_retains_v2_group_gates(scores, valid, greedy_valid, reason):
    advantages, keep, stats = valid_group_advantages(
        ["group"] * len(scores),
        scores,
        valid,
        greedy_valid,
        replace(CONFIG, normalize=False),
        greedy_scores=[0.05] * len(scores),
    )
    assert not keep.any() and not advantages.any()
    assert stats[f"moss_v2/skipped_{reason}_frac"] == 1


@pytest.mark.parametrize("valid", [[True, False], [False, False]])
def test_unmasked_groups_use_invalid_rewards_and_ignore_greedy_validity(valid):
    config = replace(CONFIG, mask_invalid=False)
    advantages, keep, stats = valid_group_advantages(["group"] * 2, [0.1, -1.5], valid, [False] * 2, config)
    np.testing.assert_allclose(advantages, [1.0, -1.0])
    assert keep.all() and stats["moss_v2/skipped_group_frac"] == 0
    assert stats["moss_v2/valid_std/mean"] == pytest.approx(0.8)


def test_unmasked_zero_variance_groups_still_skip():
    config = replace(CONFIG, mask_invalid=False)
    advantages, keep, stats = valid_group_advantages(
        ["group", "group", "singleton"], [0.1, 0.1, -1.5], [False] * 3, [False] * 3, config
    )
    assert not keep.any() and not advantages.any()
    assert stats["moss_v2/skipped_zero_std_frac"] == 1
    assert stats["moss_v2/skipped_too_few_valid_frac"] == 0


def test_remax_does_not_apply_the_std_floor():
    config = replace(CONFIG, normalize=False)
    advantages, keep, stats = valid_group_advantages(
        ["group"] * 2, [0.0, 0.005], [True] * 2, [True] * 2, config, greedy_scores=[0.001] * 2
    )
    np.testing.assert_array_equal(advantages, [-0.001, 0.004])
    assert keep.all() and stats["moss_v2/floor_hit_frac"] == 0


@pytest.mark.parametrize("gap", [0.009, 0.01, 0.011])
def test_unmasked_std_floor_boundary_includes_invalid_rewards(gap):
    advantages, keep, statistics = valid_group_advantages(
        ["group"] * 2,
        [0.0, gap],
        [True, False],
        [False] * 2,
        replace(CONFIG, mask_invalid=False),
    )
    expected_std = gap / 2
    assert keep.all()
    np.testing.assert_array_equal(advantages, np.array([-expected_std, expected_std]) / max(expected_std, 0.005))
    assert statistics["moss_v2/valid_std/mean"] == expected_std
    assert statistics["moss_v2/floor_hit_frac"] == float(expected_std < 0.005)


@pytest.mark.parametrize("mask_invalid", [True, False])
def test_invalid_gradient_follows_the_mask_switch(mask_invalid):
    advantages, keep, _ = valid_group_advantages(
        ["group"] * 3,
        [0.1, 0.3, -1.5],
        [True, True, False],
        [True] * 3,
        replace(CONFIG, mask_invalid=mask_invalid),
    )
    log_probabilities = torch.zeros((3, 4), dtype=torch.float64, requires_grad=True)
    token_mask = torch.tensor(keep).unsqueeze(1).expand(3, 4)
    token_advantages = torch.tensor(advantages).unsqueeze(1)
    loss = -(log_probabilities * token_advantages * token_mask).sum() / token_mask.sum()
    loss.backward()
    assert bool(log_probabilities.grad[2].any()) is not mask_invalid


@pytest.mark.parametrize("greedy_scores", [None, [0.1], [float("nan"), 0.1], [0.1, 0.2]])
def test_remax_rejects_missing_or_inconsistent_greedy_scores(greedy_scores):
    with pytest.raises(ValueError):
        valid_group_advantages(
            ["group"] * 2,
            [0.1, 0.2],
            [True] * 2,
            [True] * 2,
            replace(CONFIG, normalize=False),
            greedy_scores=greedy_scores,
        )


@pytest.mark.parametrize("normalize,mask_invalid", [(True, True), (False, True), (True, False)])
def test_masked_rows_get_zero_pg_and_kl_gradient_and_leave_the_denominator(normalize, mask_invalid):
    """Token-mean PG (with TIS weights) + low_var_kl as verl's ppo_loss combines them."""
    from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
    from verl.workers.config import ActorConfig

    torch.manual_seed(0)
    lengths = [5, 3, 4]
    advantages, keep, _ = valid_group_advantages(
        ["group"] * 3,
        [0.1, -1.5, 0.3],
        [True, False, True],
        [True] * 3,
        replace(CONFIG, normalize=normalize, mask_invalid=mask_invalid),
        greedy_scores=[0.05] * 3,
    )
    width = max(lengths)
    mask = torch.zeros(3, width)
    for i, (n, k) in enumerate(zip(lengths, keep, strict=True)):
        mask[i, :n] = float(k)
    log_prob = (-torch.rand(3, width)).requires_grad_()
    old = log_prob.detach() + 0.01 * torch.randn(3, width)
    ref = log_prob.detach() + 0.05 * torch.randn(3, width)
    rollout = old + 0.3 * torch.randn(3, width)
    weights = torch.exp(old - rollout).clamp(max=2.0) * mask
    adv = torch.tensor(advantages, dtype=log_prob.dtype).unsqueeze(1).expand(3, width) * mask
    config = ActorConfig(strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1, loss_agg_mode="token-mean")
    tokens = int(mask.sum())
    config.global_batch_info.update(dp_size=1, batch_num_tokens=tokens, global_batch_size=None, loss_scale_factor=None)
    pg, _ = get_policy_loss_fn("vanilla")(
        old_log_prob=old,
        log_prob=log_prob,
        advantages=adv,
        response_mask=mask.bool(),
        loss_agg_mode="token-mean",
        config=config,
        rollout_is_weights=weights,
    )
    kl = agg_loss(
        kl_penalty(log_prob, ref, "low_var_kl"), mask.bool(), "token-mean", dp_size=1, batch_num_tokens=tokens
    )
    (pg + 0.001 * kl).backward()
    assert bool(torch.count_nonzero(log_prob.grad[1])) is not mask_invalid
    assert torch.count_nonzero(log_prob.grad[0, :5]) == 5 and torch.count_nonzero(log_prob.grad[0, 5:]) == 0
    assert tokens == (9 if mask_invalid else 12)
    expected = (kl_penalty(log_prob, ref, "low_var_kl") * mask).sum() / tokens
    assert kl.item() == pytest.approx(expected.item())
    expected_pg = -(torch.exp(log_prob - old) * adv * weights * mask).sum() / tokens
    assert pg.item() == pytest.approx(expected_pg.item())


def test_v2_recipe_differs_from_r1_only_in_the_four_changes(monkeypatch):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    monkeypatch.setenv("MOSS_RL_MODEL", "/seed")
    monkeypatch.setenv("MOSS_RL_DATA", "/data.jsonl")
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    directory = Path(__file__).resolve().parents[2] / "phimm/src/recipe/phimm/config/v2611_dev/moss"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        r1 = OmegaConf.to_container(compose(config_name="window_vote"), resolve=False)
        v2 = OmegaConf.to_container(compose(config_name="window_vote_v2"), resolve=False)

    def flat(node, prefix=""):
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                out.update(flat(value, f"{prefix}{key}."))
            return out
        return {prefix[:-1]: node}

    a, b = flat(r1), flat(v2)
    diff = {k for k in a.keys() | b.keys() if a.get(k, "<absent>") != b.get(k, "<absent>")}
    # Only the loss aggregation, the TIS block and the advantage block may change.
    unexpected = sorted(
        k
        for k in diff
        if k != "actor_rollout_ref.actor.loss_agg_mode"
        and not k.startswith(("algorithm.rollout_correction", "asr.moss.advantage"))
    )
    assert not unexpected, unexpected
    assert b["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
    assert b["algorithm.rollout_correction.rollout_is"] == "token"
    assert b["algorithm.rollout_correction.rollout_is_threshold"] == 2.0
    assert b["algorithm.rollout_correction.bypass_mode"] is False
    assert b["algorithm.rollout_correction.rollout_is_batch_normalize"] is False
    assert b["algorithm.adv_estimator"] == "remax"
    assert (b["actor_rollout_ref.rollout.temperature"], b["actor_rollout_ref.rollout.n"]) == (1.0, 8)
    for key in ("asr.moss.vote.fields.word.beta", "actor_rollout_ref.actor.kl_loss_coef", "data.max_response_length"):
        assert a[key] == b[key]


def _trainer_env(monkeypatch, tmp_path, rows, lengths):
    """MossTrainerSync with an in-memory TransferQueue; the base advantage step and actor update are stubs.

    ``rows``: (uid, score, invalid) per sample; one zero-mask padding row (length 1) is appended.
    """
    tq = pytest.importorskip("transfer_queue")
    from omegaconf import OmegaConf
    from vibevoice_asr.moss import rl_agent

    store, seen = {}, {"base_calls": 0, "actor_calls": 0}
    nested = lambda xs: torch.nested.as_nested_tensor(xs, layout=torch.jagged)  # noqa: E731

    def get(keys, partition_id, select_fields):
        return {f: (store[f] if f == "extra_fields" else nested(store[f])) for f in select_fields}

    def put(keys, partition_id, fields):
        for name in fields.keys():
            store[name] = list(fields[name].unbind())

    def base_step(self, batch, metrics):
        # What the base step (rollout correction, ReMax) sees: masks already applied.
        seen["base_calls"] += 1
        seen["mask"] = [int(m.sum()) for m in store["response_mask"]]
        seen["loss_mask"] = [int(m.sum()) for m in store["loss_mask"]]
        store["advantages"] = [torch.full_like(m, 9.0, dtype=torch.float32) for m in store["response_mask"]]
        store["old_log_probs"] = [torch.zeros(len(m)) for m in store["response_mask"]]
        store["rollout_log_probs"] = [torch.full((len(m),), -0.1) for m in store["response_mask"]]
        store["rollout_is_weights"] = [torch.exp(torch.tensor(0.1)).repeat(len(m)) * m for m in store["response_mask"]]
        store["responses"] = [torch.ones(len(m), dtype=torch.int64) for m in store["response_mask"]]
        return batch

    def base_update(self, batch, metrics):
        seen["actor_calls"] += 1
        return batch

    monkeypatch.setattr(tq, "kv_batch_get", get)
    monkeypatch.setattr(tq, "kv_batch_put", put)
    monkeypatch.setattr(rl_agent.ASRTrainerSync, "_compute_advantage", base_step)
    monkeypatch.setattr(rl_agent.ASRTrainerSync, "_update_actor", base_update)

    n = len(rows) + 1
    store["response_mask"] = [torch.ones(k, dtype=torch.int64) for k in lengths] + [torch.zeros(1, dtype=torch.int64)]
    store["extra_fields"] = [
        {"reward_extra_info": {"traj_uid": u, "score": s, "invalid": bad, "greedy_invalid": 0.0, "greedy_score": 0.05}}
        for u, s, bad in rows
    ] + [{}]

    class Batch:
        keys = [f"k{i}" for i in range(n)]
        tags = [{}] * (n - 1) + [{"is_padding": True}]
        partition_id = "train"

        def __len__(self):
            return n

    trainer = object.__new__(rl_agent.MossTrainerSync)
    trainer.global_steps = 3
    trainer.config = OmegaConf.create(
        {
            "asr": {"moss": {"advantage": {"mode": "valid_group", "debug_dump_dir": str(tmp_path)}}},
            "algorithm": {"rollout_correction": {"rollout_is_threshold": 2.0}},
        }
    )
    return trainer, store, seen, Batch()


def test_trainer_masks_invalid_and_skipped_rows_before_the_base_step(monkeypatch, tmp_path):
    # Group a: 3 valid + 1 unparsed; group b: valid scores all equal (skipped); then the padding row.
    rows = [("a", 0.1, 0), ("a", 0.2, 0), ("a", 0.3, 0), ("a", -1.0, 1), ("b", 0.5, 0), ("b", 0.5, 0)]
    lengths = [4, 5, 6, 7, 3, 2]
    trainer, store, seen, batch = _trainer_env(monkeypatch, tmp_path, rows, lengths)
    metrics = {}
    trainer._compute_advantage(batch, metrics)
    trainer._update_actor(batch, metrics)

    assert seen["mask"] == [4, 5, 6, 0, 0, 0, 0] and seen["loss_mask"] == seen["mask"]
    assert seen["base_calls"] == 1 and seen["actor_calls"] == 1 and metrics["moss_v2/update_skipped"] == 0
    good = np.array([0.1, 0.2, 0.3])
    expected = (good - good.mean()) / good.std()
    for i in range(3):
        assert torch.allclose(store["advantages"][i], torch.full((lengths[i],), float(expected[i])))
    for i in range(3, 7):
        assert not store["advantages"][i].any()
    assert metrics["moss_v2/skipped_group_frac"] == 0.5 and metrics["moss_v2/skipped_zero_std_frac"] == 0.5
    assert metrics["moss_v2/invalid_frac"] == pytest.approx(1 / 6) and metrics["moss_v2/all_skipped"] == 0
    records = [json.loads(line) for f in tmp_path.iterdir() for line in f.read_text().splitlines()]
    assert len(records) == 6
    for r in records:
        assert r["adv_nonzero_outside_mask"] == 0 and r["is_weight_nonzero_outside_mask"] == 0
        assert r["is_weight_max_abs_err"] < 1e-6 and r["mask_sum"] == r["loss_mask_sum"]
        assert len(set(r["lengths"].values())) == 1


def test_trainer_skips_the_update_when_every_group_is_skipped(monkeypatch, tmp_path):
    # a: zero std; b: one valid sample. Nothing is kept, so neither the base step nor the actor runs.
    rows = [("a", 0.4, 0), ("a", 0.4, 0), ("b", 0.1, 0), ("b", -1.0, 1)]
    trainer, store, seen, batch = _trainer_env(monkeypatch, tmp_path, rows, [3, 4, 5, 6])
    metrics = {}
    trainer._compute_advantage(batch, metrics)
    trainer._update_actor(batch, metrics)
    assert seen["base_calls"] == 0 and seen["actor_calls"] == 0
    assert metrics["moss_v2/all_skipped"] == 1 and metrics["moss_v2/update_skipped"] == 1
    assert all(not m.any() for m in store["response_mask"] + store["loss_mask"] + store["advantages"])
    # The skip flag is consumed: the next step updates again.
    trainer._update_actor(batch, metrics)
    assert seen["actor_calls"] == 1 and metrics["moss_v2/update_skipped"] == 0


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("mask_invalid", [True, False])
def test_trainer_propagates_independent_switches(monkeypatch, tmp_path, normalize, mask_invalid):
    rows = [("group", 0.1, 0), ("group", 0.3, 0), ("group", -1.5, 1)]
    trainer, store, seen, batch = _trainer_env(monkeypatch, tmp_path, rows, [3, 4, 5])
    trainer.config.asr.moss.advantage.normalize = normalize
    trainer.config.asr.moss.advantage.mask_invalid = mask_invalid
    metrics = {}
    trainer._compute_advantage(batch, metrics)
    trainer._update_actor(batch, metrics)
    assert seen["mask"] == [3, 4, 0 if mask_invalid else 5, 0]
    assert seen["mask"] == seen["loss_mask"]
    assert seen["base_calls"] == 1 and seen["actor_calls"] == 1
    scores = np.array([0.1, 0.3] if mask_invalid else [0.1, 0.3, -1.5])
    expected = (scores - scores.mean()) / scores.std() if normalize else scores - 0.05
    for index, value in enumerate(expected):
        assert torch.allclose(store["advantages"][index], torch.full_like(store["advantages"][index], float(value)))
    assert metrics["moss_v2/kept_token_frac"] == (7 / 12 if mask_invalid else 1)


def test_smoke_fault_injection_produces_each_skip_reason():
    from vibevoice_asr.moss.rl_adv import inject_faults

    config = AdvantageConfig(
        mode="valid_group", debug_invalid_groups=1, debug_zero_std_groups=1, debug_invalid_samples=1
    )
    uids = [u for u in "abcd" for _ in range(3)]
    scores = [0.1, 0.2, 0.3] * 4
    s, v, touched = inject_faults(uids, scores, [True] * 12, config)
    adv, keep, stats = valid_group_advantages(uids, s, v, [True] * 12, config)
    assert stats["moss_v2/skipped_too_few_valid_frac"] == 0.25 and stats["moss_v2/skipped_zero_std_frac"] == 0.25
    assert keep.tolist() == [False] * 6 + [False, True, True] + [True] * 3
    assert touched == {0, 1, 2, 3, 4, 5, 6}
