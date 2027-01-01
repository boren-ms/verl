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
from tensordict import TensorDict

from recipe.phimm.agentic.display_clean_injection import (
    clamp_injected_advantages,
    clean_enabled,
    clean_options,
    clean_probes,
    overwrite_injected_log_probs,
    validate_clean_injection,
    verb_guard_enabled,
    verb_guard_options,
)
from recipe.phimm.agentic.distill import opd_fused_old_log_prob, opd_teacher_path
from recipe.phimm.agentic.opd import OPDActorRolloutRefWorker, compute_advantage
from recipe.phimm.agentic.scoring import _compute_reward_metrics, aggregate_error_rates, baseline_error_rates
from recipe.phimm.agentic.segment_cf import cf_min_segments, cf_segment_normalize, segment_group_stats
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.core_algos import remax_norm_by_rms_enabled, remax_norm_min_segments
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
        if clean_probes(self.config):
            self._clean_metrics(batch, list(data["extra_fields"]), metrics)
            if verb_guard_enabled(self.config):
                self._clean_metrics(batch, list(data["extra_fields"]), metrics, verb=True)

    def _clean_metrics(self, batch, extras, metrics, *, verb=False):
        groups, totals, deltas = defaultdict(list), defaultdict(float), []
        if verb:
            totals.update(
                dict.fromkeys(
                    (
                        "eligible",
                        "triggered",
                        "nonnegative_delta",
                        "guard_rejected",
                        "too_long",
                        "header_rejected",
                        "input_rejected",
                        "injected_parents",
                        "injected_rows",
                    ),
                    0.0,
                )
            )
        for key, tag, extra in zip(batch.keys, batch.tags, extras, strict=True):
            if tag.get("is_padding", False):
                continue
            is_verb = bool(extra.get("is_injected_verb_clean", False))
            if not verb and is_verb:
                continue
            injected = bool(extra.get("is_injected_clean", False))
            if verb:
                injected = is_verb
            totals["injected_rows"] += int(injected)
            if injected:
                deltas.append(extra["clean_delta_lex"])
            probe = extra.get("verb_clean_probe" if verb else "clean_probe")
            if probe is None:
                continue
            parent = key.rsplit("_", 2)[0]
            if probe["on_policy_you_know"] is not None:
                groups[parent].append(probe["on_policy_you_know"])
            totals["injected_parents"] += int(probe["injected"])
            for name in (
                "eligible",
                "triggered",
                "guard_rejected",
                "too_long",
                "header_rejected",
                "input_rejected",
                "nonnegative_delta" if verb else "nonpositive_delta",
            ):
                totals[name] += probe.get(name, 0)
        totals["trigger_rate"] = totals["triggered"] / max(totals["eligible"], 1)
        totals["delta_lex_mean"] = float(np.mean(deltas)) if deltas else 0.0
        counts = [count for group in groups.values() for count in group]
        totals["on_policy_you_know_mean"] = float(np.mean(counts)) if counts else 0.0
        totals["on_policy_you_know_variance_frac"] = (
            float(np.mean([max(group) > min(group) for group in groups.values()])) if groups else 0.0
        )
        prefix = "display_clean/verb_" if verb else "display_clean/"
        metrics.update({f"{prefix}{name}": value for name, value in totals.items()})

    def _build_replay_buffer(self):
        buffer = super()._build_replay_buffer()
        # How often the sync trainer polls TransferQueue for a finished batch (verl default 2 s, so a
        # step waits about 1 s past the end of generation on average). Scheduling only.
        interval = OmegaConf.select(self.config, "asr.replay_buffer_poll_interval", default=None)
        if interval is not None:
            buffer.poll_interval = float(interval)
        return buffer

    def _init_resource_pool_mgr(self):
        validate_clean_injection(self.config)
        super()._init_resource_pool_mgr()
        if opd_teacher_path(self.config):
            self.role_worker_mapping[Role.ActorRollout] = ray.remote(OPDActorRolloutRefWorker)

    def _compute_old_log_prob(self, batch, metrics):
        if opd_fused_old_log_prob(self.config):
            return batch  # the actor update computes it (recipe.phimm.agentic.opd.opd_ppo_loss)
        batch = super()._compute_old_log_prob(batch, metrics)
        if clean_enabled(self.config):
            validate_clean_injection(self.config)
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields", "old_log_probs", "rollout_log_probs"],
            )
            fields = TensorDict({"rollout_log_probs": overwrite_injected_log_probs(data)}, batch_size=len(batch))
            batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)
        return batch

    def _update_actor(self, batch, metrics):
        if clean_probes(self.config):
            mini_batch_size = self._get_actor_mini_batch_size(batch)
            metrics["display_clean/est_mini_batches"] = (len(batch) + mini_batch_size - 1) // mini_batch_size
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
        segnorm = cf_segment_normalize(self.config)
        opd_teacher = bool(opd_teacher_path(self.config))
        remax_rms = remax_norm_by_rms_enabled(self.config.algorithm)
        remax_norm_min_segments(self.config.algorithm)
        if segnorm and opd_teacher:
            raise ValueError("asr.segment_cf.normalize_per_segment and OPD distillation are mutually exclusive")
        if remax_rms and (segnorm or opd_teacher):
            raise ValueError(
                "algorithm.remax_norm_by_rms is mutually exclusive with asr.segment_cf.normalize_per_segment and OPD"
            )
        if opd_fused_old_log_prob(self.config):
            # The actor update computes the advantage and the token IS weights.
            correction = self.config.algorithm.get("rollout_correction", None) or {}
            compute_advantage(self.actor_rollout_wg, batch, rollout_correction=correction)
            return batch
        # Keeps the rollout-correction (token IS) weights; OPD then replaces the advantages.
        batch = super()._compute_advantage(batch, metrics)
        if opd_teacher:
            compute_advantage(self.actor_rollout_wg, batch)
            return batch
        if clean_enabled(self.config):
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["advantages", "response_mask", "extra_fields"],
            )
            verb_stats = {} if verb_guard_enabled(self.config) else None
            rows, values, clamped = clamp_injected_advantages(
                data,
                float(clean_options(self.config).get("adv_cap", 0.5)),
                [tag.get("is_padding", False) for tag in batch.tags],
                neg_cap=float(verb_guard_options(self.config).get("neg_cap", 0.10)),
                verb_stats=verb_stats,
            )
            metrics["display_clean/advantage_mean"] = float(np.mean(values)) if values else 0.0
            metrics["display_clean/advantage_clamp_frac"] = float(np.mean(clamped)) if clamped else 0.0
            if verb_stats is not None:
                metrics.update({f"display_clean/verb_{name}": value for name, value in verb_stats.items()})
            fields = TensorDict({"advantages": rows}, batch_size=len(batch))
            return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)
        if not segnorm:
            return batch
        # ReMax outcome advantages are d_i on active response_mask tokens for rows with
        # K >= min_segments; standardize each segment across the n samples of its prompt.
        # Synthetic padding, K < min_segments, and empty-mask rows keep their advantages untouched.
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages", "response_mask"]
        )
        advantages = data["advantages"]
        response_mask = data["response_mask"]
        if not advantages.is_nested or not response_mask.is_nested:
            raise ValueError("Per-segment normalization expects nested advantages and response_mask")
        rows = list(advantages.unbind())
        masks = [m > 0 for m in response_mask.unbind()]
        is_padding = [tag.get("is_padding", False) for tag in batch.tags]
        empty_mask = [not bool(mask.any()) for mask in masks]
        scores = [
            row[mask].mean().item() if not is_empty else 0.0
            for row, mask, is_empty in zip(rows, masks, empty_mask, strict=True)
        ]
        min_segments = cf_min_segments(self.config)
        stats = segment_group_stats(batch.keys, scores, is_padding, min_segments=min_segments, exclude=empty_mask)
        new_rows = []
        for row, mask, stat in zip(rows, masks, stats, strict=True):
            if stat is None:
                new_rows.append(row)
            else:
                normed = (row - stat[0]) / stat[1]
                new_rows.append(torch.where(mask, normed, torch.zeros_like(normed)))
        real = [i for i, pad in enumerate(is_padding) if not pad]
        applied = [i for i in real if stats[i] is not None]
        unapplied = [i for i in real if stats[i] is None and not empty_mask[i]]
        if real:
            metrics["segnorm/applied_frac"] = float(len(applied) / len(real))
        if applied:
            after_abs = [new_rows[i][masks[i]].abs().mean().item() for i in applied]
            metrics.update(
                {
                    "segnorm/abs_before": float(np.mean([abs(scores[i]) for i in applied])),
                    "segnorm/abs_after": float(np.mean(after_abs)),
                    "segnorm/zero_std_frac": float(np.mean([stats[i][1] <= 1e-6 for i in applied])),
                }
            )
        if unapplied:
            metrics["segnorm/unapplied_abs"] = float(np.mean([abs(scores[i]) for i in unapplied]))
        fields = TensorDict(
            {"advantages": torch.nested.as_nested_tensor(new_rows, layout=torch.jagged)}, batch_size=len(batch)
        )
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)

    def _init_dataloader(self):
        super()._init_dataloader()
        if not self.config.trainer.val_only:
            if self.config.asr.get("full_batch_actor_update", False):
                self._validate_full_batch_actor_update()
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
