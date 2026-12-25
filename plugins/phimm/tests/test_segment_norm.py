"""Per-segment d_i standardization across the n samples of a prompt (asr.segment_cf.normalize_per_segment)."""

import pytest
import torch

from recipe.phimm.agentic.segment_cf import cf_segment_normalize, segment_group_stats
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


def _hook_run(monkeypatch, normalize):
    pytest.importorskip("transfer_queue")
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from recipe.phimm.agentic import trainer as module

    keys = ["u_0_0", "u_0_1", "u_1_0", "u_1_1", "pad_x_0"]
    rows = [torch.full((n,), v) for n, v in [(3, 0.4), (2, -0.2), (4, -0.4), (1, 0.6), (1, 5.0)]]
    store = {"advantages": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    monkeypatch.setattr(module.tq, "kv_batch_get", lambda **kw: TensorDict(dict(store), batch_size=len(keys)))
    monkeypatch.setattr(module.tq, "kv_batch_put", lambda **kw: store.update(kw["fields"]) or "meta")

    class Base:
        def _compute_advantage(self, batch, metrics):
            return batch

    class Trainer(module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    trainer.config = OmegaConf.create(config(normalize_per_segment=normalize))

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.keys)

    batch = Batch(keys=keys, partition_id="train", tags=[{}] * 4 + [{"is_padding": True}])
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
