"""Single-update ReMax preserves advantages, policy loss and log-prob gradients."""

import inspect
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, TensorDict

from recipe.phimm.agentic.fused_remax import (
    FUSED_REMAX_KEY,
    FusedReMaxWorker,
    fused_remax_batch_metrics,
    fused_remax_enabled,
    fused_remax_loss,
)
from recipe.phimm.agentic.opd import IS_LEVEL_KEY, IS_THRESHOLD_KEY
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights
from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding, response_to_nested


def _nested(rows, dtype=torch.int64):
    return torch.nested.as_nested_tensor([torch.tensor(row, dtype=dtype) for row in rows], layout=torch.jagged)


@pytest.mark.parametrize("all_masked", [False, True])
def test_fused_remax_keeps_advantages_and_matches_loss_gradients(all_masked):
    def inputs():
        values = torch.tensor([-1.0, -0.5, -2.0, -0.8, -3.0, -1.3, -0.6], requires_grad=True)
        output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets=torch.tensor([0, 4, 7]))}
        masks = [[0, 0, 0], [0, 0]] if all_masked else [[0, 1, 1], [1, 1]]
        data = TensorDict(
            {
                "prompts": _nested([[1], [2]]),
                "responses": _nested([[3, 4, 5], [6, 7]]),
                "response_mask": _nested(masks),
                "advantages": _nested([[0, -0.7, -0.7], [0.4, 0.4]], torch.float32),
                "rollout_log_probs": _nested([[-1.2, -2.1, -0.9], [-3.1, -1.4]], torch.float32),
                "dp_size": NonTensorData(1),
                "batch_num_tokens": NonTensorData(max(1, sum(map(sum, masks)))),
                "global_batch_size": NonTensorData(2),
            },
            batch_size=[2],
        )
        return values, output, data

    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size=2,
        policy_loss={"loss_mode": "gspo"},
        loss_agg_mode="seq-mean-token-mean",
        use_kl_loss=False,
    )
    values, output, data = inputs()
    old = no_padding_2_padding(output["log_probs"], data).detach()
    mask = data["response_mask"].to_padded_tensor(0).float()
    weights, _ = (
        compute_rollout_correction_weights(old - data["rollout_log_probs"].to_padded_tensor(0), mask, "token", 2.0)
        if not all_masked
        else (torch.zeros_like(old), {})
    )
    separate = data.copy()
    separate["old_log_probs"] = response_to_nested(old, data["response_mask"])
    separate["rollout_is_weights"] = response_to_nested(weights, data["response_mask"])
    reference, reference_metrics = ppo_loss(config, output, separate)
    reference.backward()
    reference_gradient = values.grad.clone()

    values, output, data = inputs()
    data[FUSED_REMAX_KEY] = NonTensorData(True)
    data[IS_LEVEL_KEY] = NonTensorData("token")
    data[IS_THRESHOLD_KEY] = NonTensorData(2.0)
    validate = Mock()
    fused, metrics = fused_remax_loss(config, output, data, validate_model=validate)
    fused.backward()
    torch.testing.assert_close(fused, reference, atol=0, rtol=0)
    torch.testing.assert_close(values.grad, reference_gradient, atol=0, rtol=0)
    assert metrics.keys() == reference_metrics.keys()
    for key in metrics:
        assert metrics[key].aggregation == reference_metrics[key].aggregation
        assert metrics[key].values == reference_metrics[key].values
    validate.assert_called_once()
    assert "old_log_probs" not in data and "rollout_is_weights" not in data


def test_fused_remax_default_is_off():
    assert not fused_remax_enabled(OmegaConf.create({"asr": {}}))


def test_worker_entry_checks_actual_dp_batch_and_one_optimizer_step(monkeypatch):
    from recipe.phimm.agentic.fused_remax import ActorRolloutRefWorker

    config = SimpleNamespace(loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    worker = object.__new__(FusedReMaxWorker)
    worker.actor = SimpleNamespace(engine=Mock())
    worker.actor.engine.get_data_parallel_size.return_value = 8
    worker.actor.engine.get_data_parallel_group.return_value = None
    worker._fused_remax_diagnostics = []
    worker.loss_fn = partial(fused_remax_loss, config=config)
    original = Mock(return_value=None)
    monkeypatch.setattr(ActorRolloutRefWorker, "update_actor", original)
    data = TensorDict({"epochs": NonTensorData(1), "mini_batch_size": NonTensorData(2048)}, batch_size=[256])
    update = inspect.unwrap(FusedReMaxWorker.update_actor)
    update(worker, data)
    original.assert_called_once_with(data)
    data["epochs"] = NonTensorData(2)
    with pytest.raises(ValueError, match="one 2048-row"):
        update(worker, data)


def test_entropy_diagnostic_excludes_padding_across_unequal_micro_batches():
    config = SimpleNamespace(loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    first_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    second_mask = torch.tensor([[0.0], [1.0]])
    chunks = [
        (
            torch.zeros_like(first_mask),
            torch.zeros_like(first_mask),
            first_mask,
            None,
            None,
            torch.tensor([[2.0, 4.0], [7.0, 99.0]]),
        ),
        (
            torch.zeros_like(second_mask),
            torch.zeros_like(second_mask),
            second_mask,
            None,
            None,
            torch.tensor([[99.0], [5.0]]),
        ),
    ]
    metrics = fused_remax_batch_metrics(chunks, config)
    assert metrics["entropy"] == 5.0  # (3 + 7 + 5) / 3 valid sequences; not / 4 padded rows


def test_skip_empty_cache_preserves_gc_and_sync(monkeypatch):
    from verl.utils import memory_utils

    device = Mock()
    device.memory_reserved.return_value = 0
    device.memory_allocated.return_value = 0
    collect = Mock()
    monkeypatch.setattr(memory_utils, "get_torch_device", lambda: device)
    monkeypatch.setattr(memory_utils.gc, "collect", collect)
    memory_utils.aggressive_empty_cache(skip_empty_cache=True)
    collect.assert_called_once()
    device.synchronize.assert_called_once()
    device.empty_cache.assert_not_called()
    memory_utils.aggressive_empty_cache()
    device.empty_cache.assert_called_once()
