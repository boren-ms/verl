"""Per-segment d_i normalization across the n samples of a prompt (asr.segment_cf.normalize_per_segment[_center])."""

import pytest
import torch

from recipe.phimm.agentic.segment_cf import cf_rms_floor, cf_segment_center, cf_segment_normalize, segment_group_stats
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def config(**segment_cf):
    return {
        "algorithm": {"adv_estimator": "remax"},
        "asr": {"segment_cf": {"enable": True, "alpha": 0, "beta": 1, **segment_cf}},
    }


def test_flag_defaults_off_and_validates():
    assert cf_segment_normalize(config()) is False
    assert cf_segment_normalize({"asr": {}}) is False
    assert cf_segment_normalize(config(normalize_per_segment=True)) is True
    with pytest.raises(ValueError, match="boolean"):
        cf_segment_normalize(config(normalize_per_segment="yes"))
    with pytest.raises(ValueError, match="enable=true"):
        cf_segment_normalize({"asr": {"segment_cf": {"enable": False, "normalize_per_segment": True}}})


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


def test_single_and_constant_groups_and_padding():
    keys = ["u_0_0", "v_0_0", "v_1_0", "w_0_0", "pad_0_0"]
    scores = [0.7, 0.2, 0.2, -0.4, 9.0]
    stats = segment_group_stats(keys, scores, [False, False, False, False, True])
    assert stats[0] == (0.0, pytest.approx(1 + 1e-6))  # single sample keeps its raw d_i (GRPO convention)
    assert stats[1] == stats[2] and stats[1][1] == pytest.approx(1e-6)
    assert (scores[1] - stats[1][0]) / stats[1][1] == 0.0  # zero variance -> 0, never NaN/Inf
    assert stats[4] is None  # padding untouched


def test_center_flag_defaults_true_and_validates():
    assert cf_segment_center(config()) is True
    assert cf_segment_center(config(normalize_per_segment=True)) is True
    assert cf_segment_center(config(normalize_per_segment=True, normalize_per_segment_center=False)) is False
    with pytest.raises(ValueError, match="boolean"):
        cf_segment_center(config(normalize_per_segment=True, normalize_per_segment_center="no"))
    with pytest.raises(ValueError, match="normalize_per_segment=true"):
        cf_segment_center(config(normalize_per_segment_center=False))


def test_rms_keeps_sign_and_unit_rms():
    values = {0: [0.3, -0.1, 0.0, 0.6, -0.05, 0.2, 0.0, 0.1], 1: [-0.2, -0.4, -0.1, -0.3, -0.2, -0.6, -0.1, -0.5]}
    keys = [f"a_b_{session}_{segment}" for session in range(8) for segment in range(2)]
    scores = [values[segment][session] for session in range(8) for segment in range(2)]
    stats = segment_group_stats(keys, scores, [False] * len(keys), center=False)
    after = [(score - shift) / scale for score, (shift, scale) in zip(scores, stats, strict=True)]
    assert all(shift == 0.0 for shift, _ in stats)
    assert all((a > 0) == (s > 0) and (a < 0) == (s < 0) for a, s in zip(after, scores, strict=True))
    for segment in range(2):
        group = torch.tensor(after[segment::2], dtype=torch.float64)
        rms = torch.tensor(values[segment], dtype=torch.float64).square().mean().sqrt().item()
        assert group.square().mean().sqrt().item() == pytest.approx(rms / (rms + 1e-6), abs=1e-12)
        assert group.tolist() == pytest.approx([v / (rms + 1e-6) for v in values[segment]], abs=1e-12)
    assert all(a < 0 for a in after[1::2])  # all-negative segment stays all-negative (no centering)


def test_rms_single_zero_and_padding_guards():
    keys = ["u_0_0", "v_0_0", "v_1_0", "w_0_0", "w_1_0", "pad_0_0"]
    scores = [0.7, 0.0, 0.0, 0.5, -0.5, 9.0]
    stats = segment_group_stats(keys, scores, [False] * 5 + [True], center=False)
    after = [None if st is None else (sc - st[0]) / st[1] for sc, st in zip(scores, stats, strict=True)]
    assert after[0] == 0.0  # fewer than two samples -> 0
    assert after[1] == 0.0 and after[2] == 0.0  # RMS 0 -> 0, never NaN/Inf
    assert after[3] == pytest.approx(0.5 / (0.5 + 1e-6)) and after[4] == pytest.approx(-0.5 / (0.5 + 1e-6))
    assert stats[5] is None  # padding untouched


def test_rms_all_positive_and_tiny_values_keep_sign():
    keys = [f"p_{s}_0" for s in range(4)] + [f"t_{s}_0" for s in range(4)]
    scores = [0.1, 0.4, 0.2, 0.3] + [1e-9, -2e-9, 3e-9, 0.0]
    stats = segment_group_stats(keys, scores, [False] * 8, center=False)
    after = [(score - shift) / scale for score, (shift, scale) in zip(scores, stats, strict=True)]
    assert all(a > 0 for a in after[:4])  # all-positive segment stays all-positive
    assert [a > 0 for a in after[4:]] == [True, False, True, False] and after[5] < 0 and after[7] == 0.0
    assert all(abs(a) < 1e-2 for a in after[4:])  # epsilon dominates a near-zero RMS; no blow-up


def test_rms_padding_in_same_group_is_excluded():
    keys = ["u_0_0", "u_1_0", "u_2_0"]
    scores = [0.3, -0.4, 100.0]
    with_pad = segment_group_stats(keys, scores, [False, False, True], center=False)
    without = segment_group_stats(keys[:2], scores[:2], [False, False], center=False)
    assert with_pad[:2] == without and with_pad[2] is None
    assert without[0][1] == pytest.approx(((0.3**2 + 0.4**2) / 2) ** 0.5 + 1e-6)


def test_default_center_matches_explicit_standardization():
    keys = ["u_0_0", "u_1_0", "u_2_0", "v_0_0"]
    scores = [0.1, -0.3, 0.5, 0.2]
    assert segment_group_stats(keys, scores, [False] * 4) == segment_group_stats(keys, scores, [False] * 4, center=True)


HOOK_KEYS = ["u_0_0", "u_0_1", "u_1_0", "u_1_1", "pad_x_0"]
HOOK_ROWS = [(3, 0.4), (2, -0.2), (4, -0.4), (1, 0.6), (1, 5.0)]
HOOK_TAGS = [{}] * 4 + [{"is_padding": True}]


def _hook_run(monkeypatch, normalize, keys=HOOK_KEYS, values=HOOK_ROWS, tags=HOOK_TAGS, **extra):
    pytest.importorskip("transfer_queue")
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from recipe.phimm.agentic import trainer as module

    rows = [torch.full((n,), v) for n, v in values]
    store = {"advantages": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    monkeypatch.setattr(module.tq, "kv_batch_get", lambda **kw: TensorDict(dict(store), batch_size=len(keys)))
    monkeypatch.setattr(module.tq, "kv_batch_put", lambda **kw: store.update(kw["fields"]) or "meta")

    class Base:
        def _compute_advantage(self, batch, metrics):
            return batch

    class Trainer(module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    trainer.config = OmegaConf.create(config(normalize_per_segment=normalize, **extra))

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.keys)

    batch = Batch(keys=keys, partition_id="train", tags=tags)
    metrics = {}
    out = trainer._compute_advantage(batch, metrics)
    return out, [row.tolist() for row in store["advantages"].unbind()], metrics


def test_hook_off_leaves_advantages(monkeypatch):
    out, rows, metrics = _hook_run(monkeypatch, False)
    assert rows[0] == pytest.approx([0.4] * 3) and not metrics and out.keys[0] == "u_0_0"


def test_hook_normalizes_each_segment_across_samples(monkeypatch):
    out, rows, metrics = _hook_run(monkeypatch, True)
    s = 2**0.5 * 0.4  # std of (0.4, -0.4); segment 1: std of (-0.2, 0.6) = 2**0.5 * 0.4
    assert out == "meta"
    assert rows[0] == pytest.approx([0.4 / (s + 1e-6)] * 3) and rows[2] == pytest.approx([-0.4 / (s + 1e-6)] * 4)
    assert rows[1] == pytest.approx([-0.4 / (s + 1e-6)] * 2) and rows[3] == pytest.approx([0.4 / (s + 1e-6)])
    assert rows[4] == [5.0]  # padding untouched
    assert metrics["segnorm/abs_before"] == pytest.approx(0.4) and metrics["segnorm/zero_std_frac"] == 0.0


def test_hook_rms_divides_without_centering(monkeypatch):
    out, rows, metrics = _hook_run(monkeypatch, True, normalize_per_segment_center=False)
    r0 = (0.4**2 + 0.4**2) / 2  # segment 0: (0.4, -0.4); segment 1: (-0.2, 0.6)
    r1 = (0.2**2 + 0.6**2) / 2
    s0, s1 = r0**0.5 + 1e-6, r1**0.5 + 1e-6
    assert out == "meta"
    assert rows[0] == pytest.approx([0.4 / s0] * 3) and rows[2] == pytest.approx([-0.4 / s0] * 4)
    assert rows[1] == pytest.approx([-0.2 / s1] * 2) and rows[3] == pytest.approx([0.6 / s1])
    assert rows[4] == [5.0]  # padding untouched
    assert metrics["segnorm/sign_kept_frac"] == 1.0 and metrics["segnorm/zero_std_frac"] == 0.0


def test_hook_center_default_has_no_sign_metric(monkeypatch):
    _, _, metrics = _hook_run(monkeypatch, True)
    assert "segnorm/sign_kept_frac" not in metrics


@pytest.mark.parametrize("bad", [{"normalize_per_segment_center": False}, {"normalize_per_segment_center": "no"}])
def test_hook_rejects_invalid_center_even_when_normalize_off(monkeypatch, bad):
    with pytest.raises(ValueError, match="normalize_per_segment"):
        _hook_run(monkeypatch, False, **bad)


def test_hook_rms_single_and_all_zero_groups(monkeypatch):
    keys = ["s_0_0", "z_0_0", "z_1_0", "pad_0_0"]
    values = [(2, 0.7), (3, 0.0), (2, 0.0), (1, 4.0)]
    tags = [{}, {}, {}, {"is_padding": True}]
    _, rows, metrics = _hook_run(
        monkeypatch, True, keys=keys, values=values, tags=tags, normalize_per_segment_center=False
    )
    assert rows[0] == [0.0, 0.0]  # single sample -> 0
    assert rows[1] == [0.0] * 3 and rows[2] == [0.0] * 2  # RMS 0 -> 0, no NaN/Inf
    assert rows[3] == [4.0]  # padding untouched (upstream zero-padding contract)
    assert metrics["segnorm/sign_kept_frac"] == 1.0  # no nonzero rows -> vacuously kept


def test_rms_floor_default_and_validation():
    rms = {"normalize_per_segment": True, "normalize_per_segment_center": False}
    assert cf_rms_floor(config()) == 0.0 and cf_rms_floor({"asr": {}}) == 0.0
    assert cf_rms_floor(config(rms_floor=3e-4, **rms)) == 3e-4
    assert cf_rms_floor(config(rms_floor=0, normalize_per_segment=True)) == 0.0  # 0 is allowed with center=true
    for bad in [-1e-4, float("inf"), float("nan"), True, "1e-4", None]:
        with pytest.raises(ValueError, match="finite number"):
            cf_rms_floor(config(rms_floor=bad, **rms))
    with pytest.raises(ValueError, match="center=false"):
        cf_rms_floor(config(rms_floor=1e-4, normalize_per_segment=True))


def test_rms_floor_raises_small_nonzero_rms_only():
    # group a: RMS 0.1 (above floor); group b: RMS 1e-4 (clamped to 1e-3); group z: all zero; group s: one sample.
    keys = ["a_0_0", "a_1_0", "b_0_0", "b_1_0", "z_0_0", "z_1_0", "s_0_0"]
    scores = [0.1, -0.1, 1e-4, -1e-4, 0.0, 0.0, 0.5]
    floored = segment_group_stats(keys, scores, [False] * 7, center=False, rms_floor=1e-3)
    plain = segment_group_stats(keys, scores, [False] * 7, center=False)
    assert floored[:2] == plain[:2] and floored[4:] == plain[4:]
    assert floored[2][1] == pytest.approx(1e-3 + 1e-6) and plain[2][1] == pytest.approx(1e-4 + 1e-6)
    after = [(sc - st[0]) / st[1] for sc, st in zip(scores, floored, strict=True)]
    assert after[2] == pytest.approx(1e-4 / (1e-3 + 1e-6)) and after[3] < 0  # sign kept, magnitude shrunk
    assert after[4:] == [0.0, 0.0, 0.0]


def test_rms_floor_default_matches_previous_behavior():
    keys = [f"u_{s}_{g}" for s in range(8) for g in range(2)]
    scores = [((-1) ** s) * (s + 1) * 1e-4 * (g + 1) for s in range(8) for g in range(2)]
    assert segment_group_stats(keys, scores, [False] * 16, center=False, rms_floor=0.0) == segment_group_stats(
        keys, scores, [False] * 16, center=False
    )


def test_hook_rms_floor_metrics(monkeypatch):
    keys = ["a_0_0", "a_1_0", "b_0_0", "b_1_0", "z_0_0", "z_1_0", "pad_0_0"]
    values = [(2, 0.1), (2, -0.1), (3, 1e-4), (1, -1e-4), (2, 0.0), (2, 0.0), (1, 4.0)]
    tags = [{}] * 6 + [{"is_padding": True}]
    _, rows, metrics = _hook_run(
        monkeypatch,
        True,
        keys=keys,
        values=values,
        tags=tags,
        normalize_per_segment_center=False,
        rms_floor=1e-3,
    )
    assert rows[2] == pytest.approx([1e-4 / (1e-3 + 1e-6)] * 3) and rows[3] == pytest.approx([-1e-4 / (1e-3 + 1e-6)])
    assert rows[0] == pytest.approx([0.1 / (0.1 + 1e-6)] * 2) and rows[4] == [0.0, 0.0] and rows[6] == [4.0]
    assert metrics["segnorm/rms_clamped_frac"] == 0.5  # rows of b out of rows with nonzero finite RMS (a, b)
    assert metrics["segnorm/rms_p50"] == pytest.approx((0.1 + 1e-4) / 2)
    assert metrics["segnorm/sign_kept_frac"] == 1.0 and metrics["segnorm/zero_std_frac"] == pytest.approx(2 / 6)


def test_hook_rms_floor_rejected_with_center(monkeypatch):
    with pytest.raises(ValueError, match="center=false"):
        _hook_run(monkeypatch, True, rms_floor=1e-3)
