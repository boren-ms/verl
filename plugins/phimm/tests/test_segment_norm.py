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
"""Per-segment d_i standardization across the n samples of a prompt (asr.segment_cf.normalize_per_segment)."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_segment_cf import cf_loop, run_training  # noqa: F401

import recipe.phimm
from recipe.phimm.agentic.segment_cf import cf_beta, cf_min_segments, cf_segment_normalize, segment_group_stats
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def config(**segment_cf):
    return {
        "algorithm": {"adv_estimator": "remax"},
        "asr": {"segment_cf": {"enable": True, "alpha": 0, "beta": 1, **segment_cf}},
    }


def _flat(node, prefix=""):
    if isinstance(node, dict):
        return {k: v for key, value in node.items() for k, v in _flat(value, f"{prefix}{key}.").items()}
    if isinstance(node, list):
        return {k: v for index, value in enumerate(node) for k, v in _flat(value, f"{prefix}{index}.").items()}
    return {prefix[:-1]: node}


def test_flag_and_min_segments_defaults_and_validation():
    assert cf_segment_normalize(config()) is False
    assert cf_segment_normalize({"asr": {}}) is False
    assert cf_segment_normalize(config(normalize_per_segment=True)) is True
    assert cf_min_segments({}) == 2
    assert cf_min_segments(config(min_segments=4)) == 4
    with pytest.raises(ValueError, match="boolean"):
        cf_segment_normalize(config(normalize_per_segment="yes"))
    with pytest.raises(ValueError, match="enable=true"):
        cf_segment_normalize({"asr": {"segment_cf": {"enable": False, "normalize_per_segment": True}}})
    for bad in [0, 1, -2, 2.5, True, "4"]:
        with pytest.raises(ValueError, match="integer >= 2"):
            cf_min_segments(config(min_segments=bad))
        with pytest.raises(ValueError, match="integer >= 2"):
            cf_beta(config(min_segments=bad))
        with pytest.raises(ValueError, match="integer >= 2"):
            segment_group_stats([], [], [], min_segments=bad)


def test_matches_grpo_within_each_uid_segment_group():
    # uid "a_b" contains an underscore; 3 sessions x 2 segments, interleaved order.
    keys, scores = [], []
    values = {("a_b", 0): [0.1, -0.3, 0.5], ("a_b", 1): [2.0, 2.5, -1.0]}
    for session in range(3):
        for segment in range(2):
            keys.append(f"a_b_{session}_{segment}")
            scores.append(values[("a_b", segment)][session])
    stats = segment_group_stats(keys, scores, [False] * len(keys))
    got = [(s - m) / d for s, (m, d) in zip(scores, stats, strict=True)]
    for segment in range(2):
        rewards = torch.zeros(3, 4)
        rewards[:, -1] = torch.tensor(values[("a_b", segment)])
        expected, _ = compute_grpo_outcome_advantage(rewards, torch.ones(3, 4), index=["g"] * 3)
        assert [got[2 * s + segment] for s in range(3)] == pytest.approx(expected[:, 0].tolist(), abs=1e-6)


def test_single_constant_padding_and_min_segments_isolation():
    # u: K=1 (skipped even at default min_segments=2);
    # s: K=3 (skipped when min_segments=4, normalized when min_segments=2);
    # l: K=4 (normalized at min_segments=4);
    # v: K=2 zero-variance (normalized at min_segments=2 -> 0);
    # w: K=2 single session (mean=0, std=1 -> keeps raw d_i);
    # pad: padding row untouched.
    keys = [
        "u_0_0",
        "u_1_0",
        "s_0_0",
        "s_0_1",
        "s_0_2",
        "s_1_0",
        "s_1_1",
        "s_1_2",
        "l_0_0",
        "l_0_1",
        "l_0_2",
        "l_0_3",
        "l_1_0",
        "l_1_1",
        "l_1_2",
        "l_1_3",
        "v_0_0",
        "v_0_1",
        "v_1_0",
        "v_1_1",
        "w_0_0",
        "w_0_1",
        "pad_0_0",
    ]
    scores = [
        0.7,
        -0.3,
        0.1,
        0.2,
        0.3,
        -0.1,
        -0.2,
        -0.3,
        0.4,
        -0.2,
        0.5,
        -0.5,
        -0.4,
        0.6,
        -0.5,
        0.5,
        0.2,
        0.2,
        0.2,
        0.2,
        0.7,
        -0.4,
        9.0,
    ]
    skip = [False] * (len(keys) - 1) + [True]

    stats_k2 = segment_group_stats(keys, scores, skip, min_segments=2)
    # K=1 prompt u is skipped even at default min_segments=2!
    assert stats_k2[0] is None and stats_k2[1] is None
    # K=3 prompt s is normalized at min_segments=2.
    assert all(stats_k2[i] is not None for i in range(2, 8))
    # K=2 zero-variance prompt v -> (0.2, 1e-6) -> maps to 0.0 without NaN/Inf.
    assert stats_k2[16] == stats_k2[18] and stats_k2[16][1] == pytest.approx(1e-6)
    assert (scores[16] - stats_k2[16][0]) / stats_k2[16][1] == 0.0
    # K=2 single-session prompt w -> (0.0, 1 + 1e-6).
    assert stats_k2[20] == (0.0, pytest.approx(1 + 1e-6))
    assert stats_k2[-1] is None

    stats_k4 = segment_group_stats(keys, scores, skip, min_segments=4)
    # K=1 (u), K=3 (s), K=2 (v, w), padding all skipped when min_segments=4.
    assert all(stats_k4[i] is None for i in range(0, 8))
    assert all(stats_k4[i] is not None for i in range(8, 16))
    assert all(stats_k4[i] is None for i in range(16, len(keys)))


def test_agent_loop_and_greedy_baseline_respect_min_segments(cf_loop, monkeypatch):  # noqa: F811
    loop, rows = cf_loop
    assert len(rows) == 2

    # With min_segments=4, K=2 row stays completely untouched (shared reward, no segcf_greedy_texts).
    baseline_off, shared = run_training(loop, rows, {})
    baseline_iso, isolated = run_training(
        loop,
        rows,
        {"segment_cf": {"enable": True, "alpha": 0.0, "beta": 1.0, "min_segments": 4, "normalize_per_segment": True}},
    )
    assert "segcf_greedy_texts" not in baseline_iso
    assert baseline_iso == baseline_off
    for output, old in zip(isolated, shared, strict=True):
        assert output.reward_score == old.reward_score
        assert output.extra_fields == old.extra_fields

    # Verify ASRWorker._greedy_fields scales reward_baselines by alpha ONLY when K >= min_segments.
    _install_fake_tq_if_missing(monkeypatch)
    from recipe.phimm.agentic.agent_loop import ASRWorker

    worker_cls = ASRWorker.__ray_metadata__.modified_class
    fake = SimpleNamespace(config=loop.config)
    fake.config.asr = {
        "segment_cf": {"enable": True, "alpha": 0.0, "beta": 1.0, "min_segments": 4, "normalize_per_segment": True}
    }

    class FakeAgent:
        async def greedy_baseline(self, prompt):
            return "text", {"score": 0.25}

    fake.make_agent = lambda: FakeAgent()
    out_k2 = asyncio.run(worker_cls._greedy_fields(fake, {"asr_segments": rows}))
    assert out_k2["reward_baselines"].item() == pytest.approx(0.25)

    out_k4 = asyncio.run(worker_cls._greedy_fields(fake, {"asr_segments": rows + rows}))
    assert out_k4["reward_baselines"].item() == pytest.approx(0.0)


def _install_fake_tq_if_missing(monkeypatch):
    if "transfer_queue" not in sys.modules:
        try:
            import transfer_queue  # noqa: F401
        except ImportError:
            fake_tq = SimpleNamespace(
                kv_batch_get=lambda **kw: None,
                kv_batch_put=lambda **kw: None,
                load_checkpoint=lambda *a, **kw: None,
                KVBatchMeta=SimpleNamespace,
            )
            monkeypatch.setitem(sys.modules, "transfer_queue", fake_tq)


def _import_trainer_with_fake_tq(monkeypatch):
    """Import recipe.phimm.agentic.trainer even when transfer_queue is absent in CPU-only local venv."""
    _install_fake_tq_if_missing(monkeypatch)
    from recipe.phimm.agentic import trainer as module

    return module


def _run_hook_custom(monkeypatch, *, keys, rows, masks, tags, normalize, min_segments=2, extra_cfg=None):
    from tensordict import TensorDict

    module = _import_trainer_with_fake_tq(monkeypatch)
    store = {
        "advantages": torch.nested.as_nested_tensor(rows, layout=torch.jagged),
        "response_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged),
    }

    def fake_get(**kw):
        selected = {field: store[field] for field in kw["select_fields"]}
        return TensorDict(selected, batch_size=len(keys))

    monkeypatch.setattr(module.tq, "kv_batch_get", fake_get)
    monkeypatch.setattr(module.tq, "kv_batch_put", lambda **kw: store.update(kw["fields"]) or "meta")

    class Base:
        def _compute_advantage(self, batch, metrics):
            return batch

    class Trainer(module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    cfg = config(normalize_per_segment=normalize, min_segments=min_segments)
    if extra_cfg:
        cfg.update(extra_cfg)
    trainer.config = OmegaConf.create(cfg)

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.keys)

    batch = Batch(keys=keys, partition_id="train", tags=tags)
    metrics = {}
    out = trainer._compute_advantage(batch, metrics)
    return out, [row.tolist() for row in store["advantages"].unbind()], metrics


def _hook_run(monkeypatch, *, normalize, min_segments=2, extra_cfg=None):
    # Mix: k1 (K=1), sc2 (K=2), lf4 (K=4), pad (padding).
    keys = [
        "k1_0_0",
        "k1_1_0",
        "sc2_0_0",
        "sc2_0_1",
        "sc2_1_0",
        "sc2_1_1",
        "lf4_0_0",
        "lf4_0_1",
        "lf4_0_2",
        "lf4_0_3",
        "lf4_1_0",
        "lf4_1_1",
        "lf4_1_2",
        "lf4_1_3",
        "pad_x_0",
    ]
    vals = [
        (2, 0.05),
        (2, -0.05),
        (3, 0.10),
        (2, -0.10),
        (3, -0.10),
        (2, 0.10),
        (3, 0.4),
        (2, -0.2),
        (2, 0.3),
        (2, -0.3),
        (4, -0.4),
        (1, 0.6),
        (2, -0.3),
        (2, 0.3),
        (1, 5.0),
    ]
    rows = [torch.full((n,), v) for n, v in vals]
    masks = [torch.ones(n, dtype=torch.int64) for n, _ in vals]
    tags = [{}] * (len(keys) - 1) + [{"is_padding": True}]
    return _run_hook_custom(
        monkeypatch,
        keys=keys,
        rows=rows,
        masks=masks,
        tags=tags,
        normalize=normalize,
        min_segments=min_segments,
        extra_cfg=extra_cfg,
    )


def test_hook_off_leaves_advantages(monkeypatch):
    out, rows, metrics = _hook_run(monkeypatch, normalize=False)
    assert rows[0] == pytest.approx([0.05, 0.05])
    assert rows[6] == pytest.approx([0.4, 0.4, 0.4])
    assert not metrics
    assert out.keys[0] == "k1_0_0"


def test_hook_isolates_k1_and_sc23_when_min_segments_4(monkeypatch):
    out, rows, metrics = _hook_run(monkeypatch, normalize=True, min_segments=4)
    assert out == "meta"
    # K=1 and K=2 (sc2) rows are completely untouched!
    assert rows[0] == pytest.approx([0.05, 0.05])
    assert rows[1] == pytest.approx([-0.05, -0.05])
    assert rows[2] == pytest.approx([0.10, 0.10, 0.10])
    assert rows[3] == pytest.approx([-0.10, -0.10])
    assert rows[4] == pytest.approx([-0.10, -0.10, -0.10])
    assert rows[5] == pytest.approx([0.10, 0.10])
    # K=4 (lf4) rows are standardized per (uid, segment) across the 2 sessions.
    s0 = 2**0.5 * 0.4
    assert rows[6] == pytest.approx([0.4 / (s0 + 1e-6)] * 3)
    assert rows[10] == pytest.approx([-0.4 / (s0 + 1e-6)] * 4)
    assert rows[7] == pytest.approx([-0.4 / (s0 + 1e-6)] * 2)
    assert rows[11] == pytest.approx([0.4 / (s0 + 1e-6)])
    # Padding untouched.
    assert rows[-1] == [5.0]
    # Bucketed diagnostics: 8 applied (lf4) out of 14 non-padding rows; 6 unapplied (k1 + sc2).
    assert metrics["segnorm/applied_frac"] == pytest.approx(8 / 14)
    assert metrics["segnorm/zero_std_frac"] == 0.0
    assert metrics["segnorm/abs_before"] == pytest.approx((0.4 + 0.2 + 0.3 + 0.3 + 0.4 + 0.6 + 0.3 + 0.3) / 8)
    assert metrics["segnorm/unapplied_abs"] == pytest.approx((0.05 + 0.05 + 0.1 + 0.1 + 0.1 + 0.1) / 6)


def test_hook_rejects_opd_and_segnorm_together(monkeypatch):
    with pytest.raises(ValueError, match="mutually exclusive"):
        _hook_run(
            monkeypatch,
            normalize=True,
            extra_cfg={"distillation": {"teacher_models": {"teacher_model": {"model_path": "/tmp/teacher"}}}},
        )


def test_hook_respects_leading_zero_response_mask(monkeypatch):
    """ReMax with leading mask=0 (e.g. mask_format_tokens=true) carries unsubtracted returns on
    masked prefix tokens ([1.0, 0.5] for reward=1, baseline=0.5). Standardization must read only
    active mask==1 tokens and zero masked positions, never blowing up to +/-250000."""
    from verl.trainer.ppo.core_algos import compute_remax_outcome_advantage

    # Reproduce exact ReMax output for zero-variance group (reward=1.0, baseline=0.5) with different prefix lengths.
    rewards = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mask_pad = torch.tensor([[0, 1, 0], [0, 0, 1]], dtype=torch.int64)
    adv_pad, _ = compute_remax_outcome_advantage(rewards, torch.tensor([0.5, 0.5]), mask_pad)
    # Row 0 (len 2): [1.0, 0.5], mask [0, 1]; Row 1 (len 3): [1.0, 1.0, 0.5], mask [0, 0, 1].
    row_s0_seg0 = adv_pad[0, :2].clone()
    row_s1_seg0 = adv_pad[1, :3].clone()
    assert row_s0_seg0.tolist() == pytest.approx([1.0, 0.5])
    assert row_s1_seg0.tolist() == pytest.approx([1.0, 1.0, 0.5])

    # Segment 1 has non-zero variance (active advantages 0.4 and -0.4) with different leading mask=0 lengths.
    keys = ["p_0_0", "p_0_1", "p_1_0", "p_1_1"]
    rows = [
        row_s0_seg0,
        torch.tensor([9.0, 0.4, 0.4]),
        row_s1_seg0,
        torch.tensor([9.0, 9.0, -0.4]),
    ]
    masks = [
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1, 1], dtype=torch.int64),
        torch.tensor([0, 0, 1], dtype=torch.int64),
        torch.tensor([0, 0, 1], dtype=torch.int64),
    ]
    out, got, metrics = _run_hook_custom(
        monkeypatch, keys=keys, rows=rows, masks=masks, tags=[{}] * 4, normalize=True, min_segments=2
    )
    assert out == "meta"
    # Zero-variance segment 0: active token is 0.0 (not -250000), masked prefix tokens are 0.0.
    assert got[0] == pytest.approx([0.0, 0.0])
    assert got[2] == pytest.approx([0.0, 0.0, 0.0])
    # Non-zero-variance segment 1: std of (0.4, -0.4) = sqrt(2)*0.4, unaffected by leading 9.0 prefix!
    s1 = 2**0.5 * 0.4
    assert got[1] == pytest.approx([0.0, 0.4 / (s1 + 1e-6), 0.4 / (s1 + 1e-6)])
    assert got[3] == pytest.approx([0.0, 0.0, -0.4 / (s1 + 1e-6)])
    assert metrics["segnorm/applied_frac"] == pytest.approx(1.0)
    assert metrics["segnorm/zero_std_frac"] == pytest.approx(0.5)
    assert metrics["segnorm/abs_before"] == pytest.approx((0.5 + 0.4 + 0.5 + 0.4) / 4)
    assert metrics["segnorm/abs_after"] == pytest.approx((0.0 + 0.4 / (s1 + 1e-6) + 0.0 + 0.4 / (s1 + 1e-6)) / 4)


def test_hook_excludes_empty_mask_rows_from_stats_without_lowering_k(monkeypatch):
    """A real row with all-zero response_mask must not pollute peer sessions' mean/std,
    and when it sits at the highest segment index (K-1) it must still preserve K >= min_segments."""
    # Prompt lf has K=4 (segments 0..3), 3 sessions for seg 0..2, and ALL sessions of seg 3 are empty-mask
    # (plus session 2 of seg 0 is empty-mask). With min_segments=4, K must remain 4!
    keys = [
        "lf_0_0",
        "lf_0_1",
        "lf_0_2",
        "lf_0_3",
        "lf_1_0",
        "lf_1_1",
        "lf_1_2",
        "lf_1_3",
        "lf_2_0",
        "lf_2_1",
        "lf_2_2",
        "lf_2_3",
    ]
    rows = [
        torch.tensor([0.4, 0.4]),  # lf_0_0 active=0.4
        torch.tensor([0.2]),  # lf_0_1 active=0.2
        torch.tensor([0.1]),  # lf_0_2 active=0.1
        torch.tensor([7.0]),  # lf_0_3 ALL MASKED (highest seg idx = 3 -> K=4)
        torch.tensor([-0.4]),  # lf_1_0 active=-0.4
        torch.tensor([-0.2]),  # lf_1_1 active=-0.2
        torch.tensor([-0.1]),  # lf_1_2 active=-0.1
        torch.tensor([8.0]),  # lf_1_3 ALL MASKED
        torch.tensor([99.0]),  # lf_2_0 ALL MASKED -> must NOT pollute seg 0 mean/std!
        torch.tensor([0.0]),  # lf_2_1 active=0.0
        torch.tensor([0.0]),  # lf_2_2 active=0.0
        torch.tensor([9.0]),  # lf_2_3 ALL MASKED
    ]
    masks = [
        torch.tensor([1, 1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
    ]
    out, got, metrics = _run_hook_custom(
        monkeypatch, keys=keys, rows=rows, masks=masks, tags=[{}] * len(keys), normalize=True, min_segments=4
    )
    assert out == "meta"
    # Segment 0: only sessions 0 (0.4) and 1 (-0.4) participate; empty-mask session 2 (99.0) is excluded and untouched!
    s0 = 2**0.5 * 0.4
    assert got[0] == pytest.approx([0.4 / (s0 + 1e-6)] * 2)
    assert got[4] == pytest.approx([-0.4 / (s0 + 1e-6)])
    assert got[8] == pytest.approx([99.0])
    # All empty-mask trailing segment 3 rows stay untouched, yet K=4 was preserved so segs 0..2 were normalized.
    assert got[3] == pytest.approx([7.0])
    assert got[7] == pytest.approx([8.0])
    assert got[11] == pytest.approx([9.0])
    # Applied = 8 active rows out of 12 real rows; no active unapplied rows so unapplied_abs is omitted.
    assert metrics["segnorm/applied_frac"] == pytest.approx(8 / 12)
    assert "segnorm/unapplied_abs" not in metrics


def test_d2400_s1b_probe400_config_diff_and_isolation():
    """Probe400 differs from D_2400 only in HF init, lr/schedule, appended lf10m source, segcf 1b, and run identity."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        d2400 = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"),
            resolve=True,
        )
        probe = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_s1b_probe400"),
            resolve=True,
        )

    assert cf_beta(probe) == 1.0
    assert cf_min_segments(probe) == 4
    assert cf_segment_normalize(probe) is True

    assert probe["actor_rollout_ref"]["model"]["path"] == (
        "az://orngwus2cresco/data/boren/outputs/v2611/"
        "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/"
    )
    assert probe["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert probe["asr"]["full_batch_actor_update"] is False
    assert probe["asr"]["expected_training_rows"] == 319122
    assert probe["asr"]["expected_training_steps"] == 400
    assert probe["trainer"]["total_training_steps"] == 400
    assert probe["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] == 400
    assert probe["actor_rollout_ref"]["actor"]["optim"]["lr"] == pytest.approx(1.2e-6)
    assert probe["actor_rollout_ref"]["actor"]["optim"]["lr_warmup_steps"] == 20
    assert probe["trainer"]["test_freq"] == 100
    assert probe["trainer"]["save_freq"] == 200
    assert probe["trainer"]["val_at_end"] is True
    assert probe["trainer"]["val_before_train"] is False
    assert probe["trainer"]["resume_mode"] == "auto"
    assert probe["trainer"]["resume_from_path"] is None
    assert probe["asr"]["segment_cf"] == {
        "enable": True,
        "alpha": 0.0,
        "beta": 1.0,
        "min_segments": 4,
        "normalize_per_segment": True,
        "duration_scale_cap": None,
        "timeout_seconds": 660.0,
    }

    # Existing 22 sources and their order/quotas/rewards are 100% preserved; only the 23rd longform source is appended.
    base_mix = d2400["data"]["mix"][0]["datasource"]
    probe_mix = probe["data"]["mix"][0]["datasource"]
    assert len(base_mix) == 22 and len(probe_mix) == 23
    assert probe_mix[:22] == base_mix
    assert probe_mix[22] == {"name": "quartr_b2_2nd33_lf10m_rs2030", "sample": 1244, "shuffle": True}
    assert probe["data"]["train_data"][:17] == d2400["data"]["train_data"]
    assert len(probe["data"]["train_data"]) == 18
    assert probe["reward_map"]["quartr_b2_2nd33_lf10m_rs2030"] == "train_librispeech"
    for key, val in d2400["reward_map"].items():
        assert probe["reward_map"][key] == val

    # Full flattened key-by-key diff audit against D_2400.
    flat_d, flat_p = _flat(d2400), _flat(probe)
    added = set(flat_p) - set(flat_d)
    removed = set(flat_d) - set(flat_p)
    assert not removed, sorted(removed)
    assert all(
        k.startswith(
            (
                "_quartr_b2_2nd33_lf10m_train.",
                "data.train_data.17.",
                "data.mix.0.datasource.22.",
                "reward_map.quartr_b2_2nd33_lf10m_rs2030",
            )
        )
        or k == "trainer.val_at_end"
        for k in added
    ), sorted(added)
    assert len(added) == 39

    changed = {k for k in flat_d if flat_d[k] != flat_p[k]}
    expected_changed = {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.prometheus.served_model_name",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_warmup_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "asr.expected_training_rows",
        "asr.expected_training_steps",
        "asr.segment_cf.enable",
        "asr.segment_cf.alpha",
        "asr.segment_cf.beta",
        "asr.segment_cf.min_segments",
        "asr.segment_cf.normalize_per_segment",
        "asr.segment_cf.timeout_seconds",
        "trainer.total_training_steps",
        "trainer.test_freq",
        "trainer.resume_mode",
        "trainer.resume_from_path",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert changed == expected_changed, sorted(changed ^ expected_changed)
    assert (
        flat_p["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_d["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )
