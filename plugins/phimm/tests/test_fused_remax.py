"""Single-update ReMax preserves advantages, policy loss and log-prob gradients."""

from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, TensorDict

from recipe.phimm.agentic.fused_remax import FUSED_REMAX_KEY, fused_remax_enabled, fused_remax_loss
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
    assert metrics == reference_metrics
    validate.assert_called_once()
    assert "old_log_probs" not in data and "rollout_is_weights" not in data


def test_fused_remax_default_is_off():
    assert not fused_remax_enabled(OmegaConf.create({"asr": {}}))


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
