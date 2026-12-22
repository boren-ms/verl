"""Opt-in single-update ReMax: reuse the update forward as the proximal policy."""

from functools import partial

import numpy as np
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict

from recipe.phimm.agentic.distill import opd_teacher_path
from recipe.phimm.agentic.opd import (
    IS_LEVEL_KEY,
    IS_THRESHOLD_KEY,
    fused_advantage_and_is_weights,
    fused_batch_metrics,
    validate_fused_model,
)
from verl.protocol import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding, response_to_nested

FUSED_REMAX_KEY = "asr_fused_old_log_prob"


def fused_remax_enabled(config):
    """Validate the audited recipe; absent/false preserves the original trainer."""
    if not OmegaConf.select(config, "asr.fused_old_log_prob", default=False):
        return False
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    correction = config.algorithm.get("rollout_correction") or {}
    checks = {
        "sync ReMax without OPD or reward KL": config.trainer.v1.trainer_mode == "sync"
        and config.algorithm.adv_estimator == "remax"
        and not opd_teacher_path(config)
        and not config.algorithm.use_kl_in_reward,
        "one 2048-row mini-batch, one epoch": actor.ppo_mini_batch_size * rollout.n == 2048 and actor.ppo_epochs == 1,
        "one parameter sync step": OmegaConf.select(config, "trainer.v1.sync.parameter_sync_step") in (None, 1),
        "entropy diagnostic with zero coefficient": actor.calculate_entropy and actor.entropy_coeff == 0,
        "rollout log probabilities": rollout.calculate_log_probs,
        "no bypass, rejection sampling or batch normalization": not (
            correction.get("bypass_mode", False)
            or correction.get("rollout_rs") is not None
            or correction.get("rollout_is_batch_normalize", False)
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"asr.fused_old_log_prob requires: {', '.join(failed)}")
    return True


def fused_remax_loss(config, model_output, data, dp_group=None, diagnostics=None, validate_model=None):
    """Keep ReMax advantages; detach this forward for old log-probs and token IS."""
    if not tu.get_non_tensor_data(data, FUSED_REMAX_KEY, False):
        return ppo_loss(config, model_output, data, dp_group)
    if validate_model is not None:
        validate_model()
    old = no_padding_2_padding(model_output["log_probs"], data).detach()
    padded = data.select("response_mask", "rollout_log_probs").to_padded_tensor()
    mask = padded["response_mask"].to(old)
    level = tu.get_non_tensor_data(data, IS_LEVEL_KEY, None)
    threshold = tu.get_non_tensor_data(data, IS_THRESHOLD_KEY, None)
    # Reuse #62's exact token-IS calculation. Its OPD advantage is discarded;
    # the full-batch ReMax advantage below was computed before micro-batching.
    _, weights, _ = fused_advantage_and_is_weights(
        old, old, padded["rollout_log_probs"].to(old), mask, level, threshold
    )
    fused = data.copy()
    fused["old_log_probs"] = response_to_nested(old, data["response_mask"])
    if weights is not None:
        fused["rollout_is_weights"] = response_to_nested(weights, data["response_mask"])
    if model_output.get("entropy") is not None:
        model_output = {**model_output, "entropy": model_output["entropy"].detach()}
    loss, metrics = ppo_loss(config, model_output, fused, dp_group)
    if diagnostics is not None:
        entropy = no_padding_2_padding(model_output["entropy"], data).detach().float().cpu()
        diagnostics.append(
            (old.cpu(), padded["rollout_log_probs"].detach().cpu(), mask.cpu(), level, threshold, entropy)
        )
    return loss, metrics


def fused_remax_batch_metrics(chunks, config, dp_group=None):
    """Use the old-forward entropy denominator, excluding fully masked rows."""
    if dp_group is not None:
        gathered = [None] * torch.distributed.get_world_size(dp_group)
        torch.distributed.all_gather_object(gathered, chunks, group=dp_group)
        chunks = [chunk for rank_chunks in gathered for chunk in rank_chunks]
    if not chunks:
        return {}
    metrics = fused_batch_metrics([chunk[:5] for chunk in chunks])
    width = max(chunk[2].shape[1] for chunk in chunks)
    mask, entropy = [
        torch.cat([torch.nn.functional.pad(chunk[i].float(), (0, width - chunk[i].shape[1])) for chunk in chunks])
        for i in (2, 5)
    ]
    metrics["entropy"] = agg_loss(
        loss_mat=entropy,
        loss_mask=mask,
        loss_agg_mode=config.loss_agg_mode,
        loss_scale_factor=config.loss_scale_factor,
    ).item()
    return metrics


class FusedReMaxWorker(ActorRolloutRefWorker):
    """The standard RL worker with #62's audited forward and full-batch diagnostics."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        self._fused_remax_validated = False
        self._fused_remax_diagnostics = []
        self.loss_fn = partial(
            fused_remax_loss,
            config=self.loss_fn.keywords["config"],
            diagnostics=self._fused_remax_diagnostics,
            validate_model=self._validate_fused_remax_model,
        )
        self.actor.set_loss_fn(self.loss_fn)

    def _validate_fused_remax_model(self):
        if not self._fused_remax_validated:
            validate_fused_model(self.actor.engine.module, self.actor.model_config.hf_config)
            self._fused_remax_validated = True

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        dp_size = self.actor.engine.get_data_parallel_size()
        if (
            tu.get_non_tensor_data(data, "epochs", None) != 1
            or tu.get_non_tensor_data(data, "mini_batch_size", None) != 2048
            or len(data) * dp_size != 2048
        ):
            raise ValueError("fused ReMax requires exactly one 2048-row optimizer update")
        self._fused_remax_diagnostics.clear()
        try:
            output = super().update_actor(data)
            diagnostics = fused_remax_batch_metrics(
                self._fused_remax_diagnostics,
                self.loss_fn.keywords["config"],
                self.actor.engine.get_data_parallel_group(),
            )
            if output is not None:
                tu.get(output, "metrics").update({key: [value] for key, value in diagnostics.items()})
            return output
        finally:
            self._fused_remax_diagnostics.clear()


def compute_remax_advantage(config, batch):
    """Compute ordinary full-batch ReMax without requesting the deferred old log-probs."""
    data = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["uid", "response_mask", "rm_scores", "reward_baselines"],
    )
    mask = data["response_mask"]
    proto = DataProto(batch=data.to_padded_tensor())
    proto.batch["token_level_scores"] = proto.batch["rm_scores"]
    proto.batch["token_level_rewards"] = proto.batch["rm_scores"]
    proto.non_tensor_batch["uid"] = np.array(proto.batch.pop("uid").tolist(), dtype=object)
    proto = compute_advantage_for_multi_trajectories(
        proto,
        batch_keys=batch.keys,
        adv_estimator=config.algorithm.adv_estimator,
        gamma=config.algorithm.gamma,
        lam=config.algorithm.lam,
        num_repeat=config.actor_rollout_ref.rollout.n,
        norm_adv_by_std_in_grpo=config.algorithm.get("norm_adv_by_std_in_grpo", True),
        config=config.algorithm,
    )
    output = TensorDict(
        {field: response_to_nested(proto.batch[field], mask) for field in ("advantages", "returns")},
        batch_size=len(batch),
    )
    batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
    correction = config.algorithm.get("rollout_correction") or {}
    batch.extra_info.update(
        {
            FUSED_REMAX_KEY: True,
            IS_LEVEL_KEY: correction.get("rollout_is"),
            IS_THRESHOLD_KEY: correction.get("rollout_is_threshold", 2.0),
        }
    )
    return batch
