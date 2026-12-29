"""ASR corpus metrics and durable artifacts on the V1 trainers."""

import json
import math
from collections import defaultdict
from pathlib import Path

import blobfile as bf
import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict

from recipe.phimm.agentic.scoring import _compute_reward_metrics, aggregate_error_rates, baseline_error_rates
from recipe.phimm.agentic.segment_cf import cf_rms_floor, cf_segment_center, cf_segment_normalize, segment_group_stats
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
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

    def _compute_advantage(self, batch, metrics):
        batch = super()._compute_advantage(batch, metrics)
        # Validate both switches before the early return so invalid combinations fail closed.
        center = cf_segment_center(self.config)
        floor = cf_rms_floor(self.config)
        if not cf_segment_normalize(self.config):
            return batch
        # ReMax outcome advantages are d_i per segment row; standardize each segment across
        # the n samples of its prompt (or divide by its RMS when center=false). Padding rows
        # keep their no-op advantages.
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages"])
        advantages = data["advantages"]
        if not advantages.is_nested:
            raise ValueError("Per-segment normalization expects nested advantages")
        rows = list(advantages.unbind())
        skip = [tag.get("is_padding", False) for tag in batch.tags]
        scores = [row.mean().item() if row.numel() else 0.0 for row in rows]
        stats = segment_group_stats(batch.keys, scores, skip, center=center, rms_floor=floor)
        original = rows
        rows = [row if stat is None else (row - stat[0]) / stat[1] for row, stat in zip(rows, stats, strict=True)]
        real = [i for i, stat in enumerate(stats) if stat is not None]
        if real:
            after = [(scores[i] - stats[i][0]) / stats[i][1] for i in real]
            metrics.update(
                {
                    "segnorm/abs_before": float(np.mean([abs(scores[i]) for i in real])),
                    "segnorm/abs_after": float(np.mean([abs(value) for value in after])),
                    "segnorm/zero_std_frac": float(np.mean([stats[i][1] <= 1e-6 for i in real])),
                }
            )
            if not center:
                # Check the tensors actually written back: every nonzero element keeps its sign.
                kept = [
                    bool(torch.equal(torch.sign(rows[i])[rows[i] != 0], torch.sign(original[i])[rows[i] != 0]))
                    for i in real
                    if bool((rows[i] != 0).any())
                ]
                metrics["segnorm/sign_kept_frac"] = float(np.mean(kept)) if kept else 1.0
                # Raw (unfloored) RMS of rows in groups with >= 2 samples and nonzero RMS.
                raw = segment_group_stats(batch.keys, scores, skip, epsilon=0.0, center=False)
                rms = [raw[i][1] for i in real if 0 < raw[i][1] < math.inf]
                if rms:
                    metrics["segnorm/rms_clamped_frac"] = float(np.mean([value < floor for value in rms]))
                    for q in (10, 25, 50, 75, 90):
                        metrics[f"segnorm/rms_p{q}"] = float(np.percentile(rms, q))
        fields = TensorDict(
            {"advantages": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}, batch_size=len(batch)
        )
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)

    def _init_dataloader(self):
        super()._init_dataloader()
        if not self.config.trainer.val_only:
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
