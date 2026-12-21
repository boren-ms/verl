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
"""ASR corpus metrics and durable artifacts on the V1 trainers."""

import json
from collections import defaultdict
from pathlib import Path

import blobfile as bf
import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf

from recipe.phimm.agentic.distill import opd_fused_old_log_prob, opd_teacher_path
from recipe.phimm.agentic.opd import OPDActorRolloutRefWorker, compute_advantage
from recipe.phimm.agentic.scoring import _compute_reward_metrics, aggregate_error_rates, baseline_error_rates
from recipe.phimm.agentic.training_controls import (
    response_loop_metrics,
    transform_advantages,
    validate_advantage_floor,
)
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import _tq_supports_checkpoint
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.azure_io import upload_path
from verl.utils.fs import copy_to_local


class ASRCheckpointCallback(CheckpointCallback):
    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise ValueError("ASR durable checkpoint publication requires synchronous saves")
        remote = self.config.trainer.default_hdfs_dir
        if not remote:
            return
        upload_path(Path(checkpoint_dir) / "data.pt", f"{remote}/global_step_{global_step}/data.pt")
        queue_path = Path(checkpoint_dir) / "transfer_queue"
        if trainer.trainer_mode != "sync" and _tq_supports_checkpoint():
            upload_path(queue_path, f"{remote}/global_step_{global_step}/transfer_queue")
        # All worker uploads completed before this hook. Publish the tracker last.
        upload_path(
            Path(checkpoint_dir).parent / "latest_checkpointed_iteration.txt",
            f"{remote}/latest_checkpointed_iteration.txt",
        )


class ASRTrainerMixin:
    """Share ASR metrics and artifact handling without overriding V1 scheduling."""

    def _postprocess_advantages(self, data, batch, metrics):
        data = super()._postprocess_advantages(data, batch, metrics)
        floor = self.config.asr.get("advantage_floor")
        if floor is not None or self.config.asr.get("advantage_monitor", False):
            data.batch["advantages"], cap_metrics = transform_advantages(
                data.batch["advantages"],
                data.batch["response_mask"],
                [tag.get("is_padding", False) for tag in batch.tags],
                floor=floor,
            )
            metrics.update(cap_metrics)
        return data

    def _validate_full_batch_actor_update(self):
        """限制可变物理片 full-batch 更新仅用于同步、每步一次 actor 更新。"""
        if (
            self.trainer_mode != "sync"
            or self.use_critic
            or self.parameter_sync_step != 1
            or self.config.actor_rollout_ref.actor.ppo_epochs != 1
            or self.config.trainer.critic_warmup > 0
        ):
            raise ValueError("ASR full-batch update requires sync, no critic, one PPO epoch and parameter sync step 1")

    def _get_required_batch_multiple(self, dp_size):
        if not self.config.asr.get("full_batch_actor_update", False):
            return super()._get_required_batch_multiple(dp_size)
        self._validate_full_batch_actor_update()
        return dp_size

    def _get_actor_mini_batch_size(self, batch):
        if not self.config.asr.get("full_batch_actor_update", False):
            return super()._get_actor_mini_batch_size(batch)
        self._validate_full_batch_actor_update()
        if not len(batch):
            raise ValueError("Full-batch actor update requires a nonempty batch")
        return len(batch)

    def _get_actor_loss_batch_size(self, batch, mini_batch_size):
        if not self.config.asr.get("full_batch_actor_update", False):
            return super()._get_actor_loss_batch_size(batch, mini_batch_size)
        self._validate_full_batch_actor_update()
        real_samples = sum(not tag.get("is_padding", False) for tag in batch.tags)
        if real_samples == 0:
            raise ValueError("Full-batch actor update requires non-padding samples")
        return real_samples

    def _balance_batch(self, batch, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        if (self.config.get("opd", {}) or {}).get("mask_format_tokens", False):
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"])
            token_count = sum(
                int(mask.sum().item())
                for tag, mask in zip(batch.tags, data["response_mask"], strict=True)
                if not tag.get("is_padding", False)
            )
            if token_count == 0:
                raise ValueError("ASR header mask leaves zero trainable tokens; refusing an empty actor update")
        if self.config.asr.get("full_batch_actor_update", False):
            self._validate_full_batch_actor_update()
            metrics["asr/response_segments"] = (
                sum(not tag.get("is_padding", False) for tag in batch.tags) / self.config.actor_rollout_ref.rollout.n
            )
        return super()._balance_batch(batch, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        if opd_fused_old_log_prob(self.config):
            for key in [key for key in metrics if key.startswith(("critic/advantages/", "critic/returns/"))]:
                del metrics[key]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
        reward_infos = defaultdict(list)
        # TransferQueue may return a tensordict LinkedList, which has no tolist().
        for tag, record in zip(batch.tags, list(data["extra_fields"]), strict=True):
            if tag.get("is_padding", False):
                continue
            for key, value in record.get("reward_extra_info", {}).items():
                reward_infos[key].append(value)
        metrics.update(_compute_reward_metrics(reward_infos))
        self._monitor_training_responses(batch, metrics, timing_raw, global_steps)

    def _monitor_training_responses(self, batch, metrics, timing_raw, global_steps):
        """沿用 A1 的 cap768 连续违规停止规则，不改奖励。"""
        options = self.config.asr.get("rollout_monitor", {})
        if not options.get("enable", False):
            return
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["responses"])
        checks = [
            response_loop_metrics(response.tolist())
            for tag, response in zip(batch.tags, data["responses"].unbind(), strict=True)
            if not tag.get("is_padding", False)
        ]
        capped = sum(check["hit_token_cap"] for check in checks)
        streak = getattr(self, "_cap768_streak", 0) + 1 if capped > options.get("max_capped_segments", 10) else 0
        self._cap768_streak = streak
        metrics.update(
            {
                "asr_rollout/segments": len(checks),
                "asr_rollout/cap768": capped,
                "asr_rollout/cap768_fraction": capped / max(len(checks), 1),
                "asr_rollout/cap768_streak": streak,
                "asr_rollout/rep5_mean": sum(check["token_rep5"] for check in checks) / max(len(checks), 1),
                "asr_rollout/rep5_max": max((check["token_rep5"] for check in checks), default=0.0),
                "asr_rollout/high_rep5": sum(check["high_repetition"] for check in checks),
                "asr_rollout/high_rep5_fraction": sum(check["high_repetition"] for check in checks)
                / max(len(checks), 1),
            }
        )
        if streak >= options.get("patience", 10):
            metrics["asr_rollout/watchdog_stop"] = 1
            self.logger.log(data=metrics, step=global_steps)
            rollout_dir = self.config.trainer.get("rollout_data_dir")
            if rollout_dir:
                self._log_rollout_data(batch, timing_raw, rollout_dir)
            if self.config.trainer.save_freq <= 0 or (
                global_steps % self.config.trainer.save_freq != 0 and global_steps != self.total_training_steps
            ):
                self._save_checkpoint()
            self._shutdown_dump_executor()
            raise RuntimeError(f"ASR rollout watchdog stopped after {streak} consecutive cap768 violations")

    def _build_replay_buffer(self):
        buffer = super()._build_replay_buffer()
        # How often the sync trainer polls TransferQueue for a finished batch (verl default 2 s, so a
        # step waits about 1 s past the end of generation on average). Scheduling only.
        interval = OmegaConf.select(self.config, "asr.replay_buffer_poll_interval", default=None)
        if interval is not None:
            buffer.poll_interval = float(interval)
        return buffer

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        if opd_teacher_path(self.config):
            self.role_worker_mapping[Role.ActorRollout] = ray.remote(OPDActorRolloutRefWorker)

    def _compute_old_log_prob(self, batch, metrics):
        if opd_fused_old_log_prob(self.config):
            return batch  # the actor update computes it (recipe.phimm.agentic.opd.opd_ppo_loss)
        return super()._compute_old_log_prob(batch, metrics)

    def _update_actor(self, batch, metrics):
        batch = super()._update_actor(batch, metrics)
        if opd_fused_old_log_prob(self.config):
            # The fused loss reports what the old log-prob stage used to: actor/entropy,
            # training/rollout_probs_diff_*, rollout_corr/* (see recipe.phimm.agentic.opd.opd_ppo_loss).
            for key in [k for k in metrics if k.startswith(("actor/training/", "actor/rollout_corr/"))]:
                metrics[key.removeprefix("actor/")] = metrics.pop(key)
            if "actor/entropy_loss" in metrics:
                metrics["actor/entropy"] = metrics["actor/entropy_loss"]
        return batch

    def _compute_advantage(self, batch, metrics):
        if opd_fused_old_log_prob(self.config):
            # The actor update computes the advantage and the token IS weights.
            correction = self.config.algorithm.get("rollout_correction", None) or {}
            compute_advantage(self.actor_rollout_wg, batch, rollout_correction=correction)
            return batch
        # Keeps the rollout-correction (token IS) weights; OPD then replaces the advantages.
        batch = super()._compute_advantage(batch, metrics)
        if opd_teacher_path(self.config):
            compute_advantage(self.actor_rollout_wg, batch)
        return batch

    def _init_dataloader(self):
        super()._init_dataloader()
        if not self.config.trainer.val_only:
            validate_advantage_floor(self.config.asr.get("advantage_floor"))
            if self.config.asr.get("full_batch_actor_update", False):
                self._validate_full_batch_actor_update()
            monitor = self.config.asr.get("rollout_monitor", {})
            if monitor.get("enable", False) and (
                self.trainer_mode != "sync"
                or monitor.get("patience", 10) < 1
                or monitor.get("max_capped_segments", 10) < 0
            ):
                raise ValueError("ASR rollout monitor requires sync, positive patience and nonnegative threshold")
            expected_rows = self.config.asr.get("expected_training_rows")
            expected_steps = self.config.asr.get("expected_training_steps")
            if expected_rows is not None and len(self.train_dataset) != expected_rows:
                raise ValueError(f"ASR training row count changed: {len(self.train_dataset)}")
            if expected_steps is not None and self.total_training_steps != expected_steps:
                raise ValueError(f"ASR training target changed: {self.total_training_steps}")

    def _load_checkpoint(self):
        remote = self.config.trainer.default_hdfs_dir
        mode = self.config.trainer.resume_mode
        if mode == "disable" or not remote or not remote.startswith("az://"):
            return super()._load_checkpoint()
        marker = f"{remote}/latest_checkpointed_iteration.txt"
        if mode == "auto" and not bf.exists(marker):
            # Unique experiment root: an absent remote marker means no committed step.
            return super()._load_checkpoint()
        if mode == "resume_path":
            checkpoint = self.config.trainer.resume_from_path
            if not checkpoint.startswith("az://"):
                return super()._load_checkpoint()
            step = int(checkpoint.rstrip("/").rsplit("global_step_", 1)[-1])
        else:
            with bf.BlobFile(marker, "r") as stream:
                step = int(stream.read().strip())
            checkpoint = f"{remote}/global_step_{step}"
        self.global_steps = step
        self.actor_rollout_wg.load_checkpoint(local_path=f"{checkpoint}/actor", del_local_after_load=False)
        if self.use_critic:
            raise ValueError("This ReMax ASR adapter does not use a critic")
        state = torch.load(copy_to_local(f"{checkpoint}/data.pt"), weights_only=False)
        self.train_dataloader.load_state_dict(state)
        print(
            "ASR_RESUME_STATE="
            + json.dumps(
                {
                    "step": self.global_steps,
                    "checkpoint": checkpoint,
                    "dataloader_state_restored": True,
                    "snapshot_step": state.get("_snapshot", {}).get("_snapshot_step"),
                }
            ),
            flush=True,
        )
        if self.trainer_mode != "sync" and _tq_supports_checkpoint():
            queue_path = f"{checkpoint}/transfer_queue"
            if bf.exists(queue_path):
                # TransferQueue storage actors must see the restored snapshot on every node.
                cache_dir = str(Path(self.config.trainer.default_local_dir) / "remote_queue_cache")
                tq.load_checkpoint(copy_to_local(queue_path, cache_dir=cache_dir))

    def _write_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps):
        super()._write_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps)
        remote = self.config.asr.validation_remote_dir
        if remote:
            upload_path(Path(dump_path) / f"{global_steps}.jsonl", f"{remote}/{global_steps}.jsonl")
        # Keep the canonical per-dataset result paths used by ASR comparison tools.
        groups = {}
        filename = Path(dump_path) / f"{global_steps}.jsonl"
        with filename.open() as stream:
            for line in stream:
                row = json.loads(line)
                groups.setdefault(row["asr_data_source"], []).append(row)
        for source, rows in groups.items():
            target = Path(dump_path) / source / f"{global_steps}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if remote:
                upload_path(target, f"{remote}/{source}/{global_steps}.jsonl")

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        numeric = {
            key: values
            for key, values in reward_extra_infos_dict.items()
            if values and all(isinstance(value, int | float) for value in values)
        }
        metrics = super()._val_metrics_update(data_sources, sample_uids, numeric, sample_turns)
        metrics.update(aggregate_error_rates(data_sources, reward_extra_infos_dict))
        metrics.update(baseline_error_rates(metrics, self.config.asr.get("validation_baseline")))
        metrics = {key: value.item() if isinstance(value, np.generic) else value for key, value in metrics.items()}
        destination = Path(self.config.trainer.validation_data_dir) / f"{self.global_steps}.metrics.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"step": self.global_steps, "metrics": metrics}, indent=2))
        if self.config.asr.validation_remote_dir:
            upload_path(destination, f"{self.config.asr.validation_remote_dir}/{destination.name}")
        return metrics


class ASRTrainerSync(ASRTrainerMixin, PPOTrainerSync):
    """ASR artifacts with synchronous V1 scheduling."""


class ASRTrainerColocateAsync(ASRTrainerMixin, PPOTrainerColocateAsync):
    """ASR artifacts with colocated async V1 scheduling and partial rollout."""
