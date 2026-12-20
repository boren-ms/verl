"""ASR corpus metrics and durable artifacts on the V1 trainers."""

import json
from collections import defaultdict
from pathlib import Path

import blobfile as bf
import numpy as np
import torch
import transfer_queue as tq

from recipe.phimm.agentic.loopguard import loopguard_rewards, response_loop_metrics
from recipe.phimm.agentic.rollout_dump import detailed_response_record
from recipe.phimm.agentic.scoring import _compute_reward_metrics, aggregate_error_rates, baseline_error_rates
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.v1.trainer_base import _tq_supports_checkpoint
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.azure_io import upload_path
from verl.utils.fs import copy_to_local
from verl.workers.utils.padding import response_from_nested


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

    def _validate_diagnostic_run(self):
        steps = self.config.asr.get("diagnostic_steps", 0)
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
            raise ValueError("asr.diagnostic_steps must be a nonnegative integer")
        if not steps:
            return
        trainer = self.config.trainer
        if (
            not self.config.asr.get("detailed_rollout_dump", False)
            or not self.config.asr.get("full_batch_actor_update", False)
            or self.config.asr.get("reset_dataloader_on_resume", False)
            or self.trainer_mode != "sync"
            or trainer.resume_mode != "resume_path"
            or not trainer.resume_from_path
            or trainer.save_freq > 0
            or trainer.test_freq > 0
            or trainer.get("val_before_train", True)
            or trainer.get("val_only", False)
            or not trainer.get("rollout_data_dir")
        ):
            raise ValueError(
                "ASR diagnostics require exact resume, detailed full-batch dumps and no saves or validation"
            )

    def on_train_begin(self):
        super().on_train_begin()
        self._validate_diagnostic_run()
        steps = self.config.asr.get("diagnostic_steps", 0)
        if steps:
            if self.global_steps + steps - 1 > self.total_training_steps:
                raise ValueError("Diagnostic updates exceed the original scheduler horizon")
            self._diagnostic_last_step = self.global_steps + steps - 1

    def _should_stop_training(self):
        last_step = getattr(self, "_diagnostic_last_step", None)
        return (last_step is not None and self.global_steps > last_step) or super()._should_stop_training()

    def _compute_advantage(self, batch, metrics):
        if self.config.asr.get("loopguard", {}).get("enable", False):
            if self.config.asr.get("segment_cf", {}).get("enable", False):
                raise ValueError("Loopguard cannot replace per-segment counterfactual rewards")
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["responses", "rm_scores"]
            )
            score_rows = list(data["rm_scores"].unbind())
            if any(row.numel() == 0 or torch.count_nonzero(row[:-1]).item() for row in score_rows):
                raise ValueError("Loopguard requires the ASR sparse terminal outcome reward")
            original = [row[-1].item() for row in score_rows]
            adjusted, loop_metrics = loopguard_rewards(
                batch.keys,
                [row.tolist() for row in data["responses"].unbind()],
                original,
                enabled=True,
                padding=[tag.get("is_padding", False) for tag in batch.tags],
            )
            metrics.update(loop_metrics)
            changed = [index for index in range(len(original)) if adjusted[index] != original[index]]
            if changed:
                for index in changed:
                    score_rows[index] = score_rows[index].clone()
                    score_rows[index][-1] = adjusted[index]
                data["rm_scores"] = torch.nested.as_nested_tensor(score_rows, layout=torch.jagged)
                tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("rm_scores"))
        return super()._compute_advantage(batch, metrics)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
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
        previous_streak = getattr(self, "_cap768_streak", options.get("initial_cap_streak", 0))
        streak = previous_streak + 1 if capped > options.get("max_capped_segments", 10) else 0
        self._cap768_streak = streak
        metrics.update(
            {
                "asr_rollout/segments": len(checks),
                "asr_rollout/cap768": capped,
                "asr_rollout/cap768_streak": streak,
                "asr_rollout/rep5_mean": sum(check["token_rep5"] for check in checks) / max(len(checks), 1),
                "asr_rollout/rep5_max": max((check["token_rep5"] for check in checks), default=0.0),
                "asr_rollout/high_rep5": sum(check["high_repetition"] for check in checks),
            }
        )
        if streak >= options.get("patience", 10):
            metrics["asr_rollout/watchdog_stop"] = 1
            self.logger.log(data=metrics, step=global_steps)
            rollout_dir = self.config.trainer.get("rollout_data_dir")
            if rollout_dir:
                self._log_rollout_data(batch, timing_raw, rollout_dir)
            if not self.config.asr.get("diagnostic_steps", 0) and (
                self.config.trainer.save_freq <= 0
                or (global_steps % self.config.trainer.save_freq != 0 and global_steps != self.total_training_steps)
            ):
                self._save_checkpoint()
            self._shutdown_dump_executor()
            raise RuntimeError(f"ASR rollout watchdog stopped after {streak} consecutive cap768 violations")

    def _init_dataloader(self):
        super()._init_dataloader()
        self._validate_diagnostic_run()
        if not self.config.trainer.val_only:
            expected_rows = self.config.asr.get("expected_training_rows")
            expected_steps = self.config.asr.get("expected_training_steps")
            if expected_rows is not None and len(self.train_dataset) != expected_rows:
                raise ValueError(f"ASR training row count changed: {len(self.train_dataset)}")
            if expected_steps is not None and self.total_training_steps != expected_steps:
                raise ValueError(f"ASR training target changed: {self.total_training_steps}")
            if self.config.asr.get("reset_dataloader_on_resume", False):
                self._validate_reset_schedule()
            if self.config.asr.get("full_batch_actor_update", False):
                self._validate_full_batch_actor_update()
            monitor = self.config.asr.get("rollout_monitor", {})
            if monitor.get("enable", False) and (
                self.trainer_mode != "sync"
                or monitor.get("patience", 10) < 1
                or monitor.get("max_capped_segments", 10) < 0
                or not 0 <= monitor.get("initial_cap_streak", 0) < monitor.get("patience", 10)
            ):
                raise ValueError(
                    "ASR rollout monitor requires sync, positive patience, nonnegative threshold and valid streak"
                )

    def _validate_reset_schedule(self):
        """Reject reset runs whose epoch limit prevents reaching the absolute target."""
        capacity = self.steps_per_epoch * self.config.trainer.total_epochs
        if self.steps_per_epoch <= 0 or capacity < self.total_training_steps:
            raise ValueError(
                "asr.reset_dataloader_on_resume requires steps_per_epoch * total_epochs "
                f">= total_training_steps; got {self.steps_per_epoch} * "
                f"{self.config.trainer.total_epochs} < {self.total_training_steps}"
            )

    def _validate_full_batch_actor_update(self):
        """Restrict full-batch updates to a single synchronous actor update per step."""
        if (
            self.trainer_mode != "sync"
            or self.use_critic
            or self.parameter_sync_step != 1
            or self.config.actor_rollout_ref.actor.ppo_epochs != 1
            or self.config.trainer.critic_warmup > 0
        ):
            raise ValueError(
                "asr.full_batch_actor_update requires sync, no critic, parameter_sync_step=1, "
                "ppo_epochs=1 and critic_warmup=0"
            )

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

    def _update_actor(self, batch, metrics):
        if self.config.asr.get("detailed_rollout_dump", False):
            self._validate_full_batch_actor_update()
            if not self.config.asr.get("full_batch_actor_update", False):
                raise ValueError("Detailed rollout dumps require asr.full_batch_actor_update")
            if self.config.actor_rollout_ref.actor.shuffle:
                raise ValueError("Detailed rollout dumps require actor.shuffle=False")
            if self.config.actor_rollout_ref.actor.policy_loss.loss_mode != "gspo":
                raise ValueError("Detailed rollout dumps currently support GSPO only")
            batch.extra_info["dump_actor_log_probs"] = True
        if (self.config.get("opd", {}) or {}).get("mask_format_tokens", False):
            batch.extra_info["reject_empty_loss"] = True
        return super()._update_actor(batch, metrics)

    def _log_rollout_data(self, batch, timing_raw, rollout_data_dir):
        if not self.config.asr.get("detailed_rollout_dump", False):
            return super()._log_rollout_data(batch, timing_raw, rollout_data_dir)
        fields = [
            "prompts",
            "responses",
            "rm_scores",
            "reward_model",
            "response_mask",
            "old_log_probs",
            "rollout_log_probs",
            "advantages",
            "actor_update_log_probs",
            "rollout_is_weights",
            "extra_fields",
        ]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        current = response_from_nested(data["actor_update_log_probs"], data["response_mask"])
        actor = self.config.actor_rollout_ref.actor
        correction = self.config.algorithm.rollout_correction
        if correction.rollout_is != "token" or correction.rollout_is_batch_normalize:
            raise ValueError("Detailed rollout dumps require non-normalized token TIS")
        records = []
        extra_fields = list(data["extra_fields"])
        reward_models = list(data["reward_model"])
        for index, (key, tag) in enumerate(zip(batch.keys, batch.tags, strict=True)):
            if tag.get("is_padding", False):
                continue
            extra = extra_fields[index]
            record = detailed_response_record(
                data["responses"][index],
                data["response_mask"][index],
                current[index],
                data["old_log_probs"][index],
                data["rollout_log_probs"][index],
                data["advantages"][index],
                data["rollout_is_weights"][index],
                clip_low=actor.clip_ratio_low,
                clip_high=actor.clip_ratio_high,
                tis_cap=float(correction.rollout_is_threshold),
            )
            record["greedy"] = extra.get("asr_greedy_dump")
            record["reward_extra_info"] = extra.get("reward_extra_info", {})
            record["no_repeat_ngram"] = {
                "size": self.config.actor_rollout_ref.rollout.custom.no_repeat_ngram_size,
                "window_size": self.config.actor_rollout_ref.rollout.custom.no_repeat_ngram_window_size,
                "token_changed": [None] * len(record["response_token_ids"]),
                "availability": "not_exposed_by_vllm; no counterfactual sampling recorded",
            }
            parts = key.rsplit("_", 2)
            sort_key = (parts[0], int(parts[1]), int(parts[2]))
            records.append((sort_key, index, key, record))
        records.sort(key=lambda item: item[0])
        self._dump_generations(
            inputs=[
                self.tokenizer.decode(data["prompts"][index], skip_special_tokens=True) for _, index, _, _ in records
            ],
            outputs=[
                self.tokenizer.decode(data["responses"][index], skip_special_tokens=True) for _, index, _, _ in records
            ],
            gts=[reward_models[index].get("ground_truth") for _, index, _, _ in records],
            scores=[data["rm_scores"][index].sum().item() for _, index, _, _ in records],
            reward_extra_infos_dict={
                "uid": [key for _, _, key, _ in records],
                "diagnostics": [record for _, _, _, record in records],
            },
            dump_path=rollout_data_dir,
        )

    def _balance_batch(self, batch, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        options = self.config.get("opd", {}) or {}
        if options.get("mask_format_tokens", False):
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
            real_samples = sum(not tag.get("is_padding", False) for tag in batch.tags)
            metrics["asr/response_segments"] = real_samples / self.config.actor_rollout_ref.rollout.n
        return super()._balance_batch(batch, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    def _load_checkpoint(self):
        remote = self.config.trainer.default_hdfs_dir
        mode = self.config.trainer.resume_mode
        reset_dataloader = self.config.asr.get("reset_dataloader_on_resume", False)
        if reset_dataloader and mode != "disable":
            if mode != "resume_path" or not str(self.config.trainer.resume_from_path).startswith("az://"):
                raise ValueError("asr.reset_dataloader_on_resume requires an explicit az:// resume_path")
            if not remote or not remote.startswith("az://") or self.trainer_mode != "sync":
                raise ValueError("asr.reset_dataloader_on_resume requires a synchronous ASR Azure run")
            self._validate_reset_schedule()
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
        state = {}
        if not reset_dataloader:
            state = torch.load(copy_to_local(f"{checkpoint}/data.pt"), weights_only=False)
            self.train_dataloader.load_state_dict(state)
        print(
            "ASR_RESUME_STATE="
            + json.dumps(
                {
                    "step": self.global_steps,
                    "checkpoint": checkpoint,
                    "dataloader_state_restored": not reset_dataloader,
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
        validation_dir = self.config.trainer.get("validation_data_dir")
        if not validation_dir or Path(dump_path).resolve() != Path(validation_dir).resolve():
            rollout_remote = self.config.asr.get("rollout_remote_dir")
            if rollout_remote:
                upload_path(Path(dump_path) / f"{global_steps}.jsonl", f"{rollout_remote}/{global_steps}.jsonl")
            return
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
