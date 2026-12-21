"""The trainer gives reference rows the actor's old log-probs as rollout log-probs (rollout IS weight 1)."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from recipe.phimm.agentic import trainer as trainer_module


def nested(rows):
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def test_reference_metrics_count_trajectories_not_segments(monkeypatch):
    reference = {"luffy_reference": 1.0}
    records = [
        {"score": 0.1},
        {**reference, "luffy_ref_adv": 0.5, "luffy_ref_truncated": 1.0},
        reference,
        reference,
        {**reference, "luffy_ref_adv": 0.1, "luffy_ref_truncated": 0.0},
        reference,
    ]
    monkeypatch.setattr(
        trainer_module,
        "tq",
        SimpleNamespace(
            kv_batch_get=lambda **kwargs: {"extra_fields": [{"reward_extra_info": record} for record in records]}
        ),
    )

    class Base:
        def _compute_metrics(self, *args):
            pass

    class Trainer(trainer_module.ASRTrainerMixin, Base):
        config = OmegaConf.create({"asr": {"reference_trajectory": {"enable": True}}})

    batch = SimpleNamespace(keys=list(range(len(records))), partition_id="train", tags=[{}] * len(records))
    metrics = {}
    Trainer()._compute_metrics(batch, metrics, {}, 1, 0)
    assert {key: value for key, value in metrics.items() if key.startswith("luffy/")} == {
        "luffy/ref_count": 2.0,
        "luffy/ref_adv_mean": 0.3,
        "luffy/ref_truncated_frac": 0.5,
    }
    assert metrics["reward-core/score/mean"] == 0.1


@pytest.mark.parametrize("enabled", [True, False])
def test_reference_rows_get_old_log_probs_as_rollout_log_probs(monkeypatch, enabled):
    lengths = [3, 2, 4, 1]  # sampled, reference, sampled, padding row copying a reference flag (empty mask)
    old = [torch.full((n,), -0.1 * (i + 1)) for i, n in enumerate(lengths)]
    rollout = [torch.full((n,), -1.0 * (i + 1)) for i, n in enumerate(lengths)]
    rollout[1] = torch.zeros(lengths[1])  # the agent loop's placeholder for the reference row
    masks = [torch.ones(n, dtype=torch.int64) for n in lengths]
    masks[3] = torch.zeros(1, dtype=torch.int64)
    store = TensorDict(
        {
            "luffy_reference": torch.tensor([0, 1, 0, 1]),
            "old_log_probs": nested(old),
            "entropy": nested([torch.ones(n) for n in lengths]),
            "rollout_log_probs": nested(rollout),
            "response_mask": nested(masks),
            "responses": nested([torch.arange(n) for n in lengths]),
        },
        batch_size=[4],
    )
    puts, debug_rows = [], []

    def kv_batch_get(keys, partition_id, select_fields):
        return store.select(*select_fields)

    monkeypatch.setattr(
        trainer_module,
        "tq",
        SimpleNamespace(kv_batch_get=kv_batch_get, kv_batch_put=lambda **kwargs: puts.append(kwargs)),
    )
    monkeypatch.setattr(trainer_module, "calculate_debug_metrics", lambda data: debug_rows.append(len(data)) or {})

    class Base:
        def _compute_old_log_prob(self, batch, metrics):
            return batch

    class Trainer(trainer_module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    trainer.config = OmegaConf.create(
        {
            "asr": {"reference_trajectory": {"enable": enabled}},
            "actor_rollout_ref": {"rollout": {"calculate_log_probs": True}},
        }
    )
    batch = type("Batch", (), {"keys": ["a", "b", "c", "d"], "partition_id": "train", "__len__": lambda self: 4})()
    metrics = {}
    assert trainer._compute_old_log_prob(batch, metrics) is batch
    if not enabled:
        assert puts == [] and metrics == {}
        return
    (put,) = puts
    written = put["fields"]["rollout_log_probs"]
    assert [row.numel() for row in written.unbind()] == lengths
    # Reference row: actor old log-probs, so exp(old - rollout) = 1. Sampled and padding rows keep their values.
    assert torch.equal(written.unbind()[1], old[1])
    for index in (0, 2, 3):
        assert torch.equal(written.unbind()[index], rollout[index])
    assert not any(key.startswith("luffy/") for key in metrics)
    # Rollout-vs-actor debug metrics only over the two real sampled rows.
    assert debug_rows == [2]
