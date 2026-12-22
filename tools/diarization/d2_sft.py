"""复用 native SFT，添加单 epoch、seed KL 守卫及中检断点。"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from d2_sft_data import OneEpochSampler
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict.tensorclass import NonTensorData
from torchdata.stateful_dataloader import StatefulDataLoader

from recipe.phimm.sft.checkpoint import build_checkpoint_handler
from verl.trainer.ppo.core_algos import kl_penalty
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint import OrchestrationMode
from verl.utils.dataset.dataset_utils import SFTTensorCollator
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
from verl.utils.tracking import Tracking
from verl.workers.utils.losses import sft_loss


def used_budget(path):
    state = json.loads(Path(path).read_text())
    return state["prior_gpu_h"] + 8 * (time.time() - state["allocation_epoch"]) / 3600


def restore_constant_lr(engine, step):
    """获批的 s5 分叉保留优化器矩，只覆盖恢复状态中的 constant lr。"""
    if step == 5:
        for group in engine.optimizer.param_groups:
            group["lr"] = group["initial_lr"] = 1e-6
        engine.lr_scheduler.base_lrs = [1e-6] * len(engine.optimizer.param_groups)
        engine.lr_scheduler._last_lr = [1e-6] * len(engine.optimizer.param_groups)
    if any(group["lr"] != 1e-6 for group in engine.optimizer.param_groups):
        raise ValueError("Resumed lr1e-6 branch has incorrect optimizer learning rate")
    if any(value != 1e-6 for value in engine.lr_scheduler.base_lrs):
        raise ValueError("Resumed lr1e-6 branch has incorrect scheduler base learning rate")


class D2Trainer(SFTTrainer):
    def _build_dataset(self):
        # native 工厂尚不支持 MOSS；与冻结 v2 一样显式加载官方音频 processor。
        if self.model_config.processor is None:
            from transformers import AutoProcessor

            self.model_config.processor = AutoProcessor.from_pretrained(
                self.model_config.local_tokenizer_path, trust_remote_code=True, fix_mistral_regex=True
            )
        super()._build_dataset()

    def _stop(self, directory, step, reason, metrics=None, save=True):
        if save and step > 0:
            self._save_checkpoint(step)
        if self.rank == 0:
            marker = {"step": step, "reason": reason, **(metrics or {})}
            (directory / "stop.json").write_text(json.dumps(marker, indent=2) + "\n")
            print("D2_STOP", json.dumps(marker), flush=True)

    def _save_checkpoint(self, step):
        marker = Path(self.config.trainer.default_local_dir) / "checkpoint-writing.json"
        if self.rank == 0:
            marker.write_text(json.dumps({"step": step}) + "\n")
        dist.barrier()
        self.ckpt_handler.save_checkpoint(step)
        dist.barrier()
        if self.rank == 0:
            marker.unlink()

    def _budget(self):
        value = torch.tensor(
            [
                max(
                    used_budget(self.config.trainer.budget_file),
                    60 if (Path(self.config.trainer.default_local_dir) / "budget-stop-request.json").exists() else 0,
                )
                if self.rank == 0
                else 0
            ],
            dtype=torch.float64,
            device=self.device_name,
        )
        dist.broadcast(value, src=0)
        return value.item()

    def _build_dataloader(self):
        if self.val_dataset is not None or self.engine.get_data_parallel_size() != 8:
            raise ValueError("D2 requires exactly eight DP ranks and offline evaluation")
        self.global_batch_size = 8
        self.train_batch_size_per_dp = 1
        self.train_sampler = OneEpochSampler(self.train_dataset, self.engine.get_data_parallel_rank(), 8)
        self.train_dataloader = StatefulDataLoader(
            self.train_dataset,
            batch_size=1,
            sampler=self.train_sampler,
            collate_fn=SFTTensorCollator("no_padding"),
            num_workers=0,
            drop_last=False,
        )
        self.val_dataloader = None

    def _build_engine(self):
        super()._build_engine()
        self.training_client.set_loss_fn(self._loss)

    def _build_ckpt_handler(self):
        self.ckpt_handler = build_checkpoint_handler(
            self, engine=self.engine, mode=OrchestrationMode.SPMD, lora_meta=self._get_lora_train_meta()
        )

    def _loss(self, model_output, data, dp_group=None):
        loss, metrics = sft_loss(None, model_output, data, dp_group)
        with torch.no_grad():
            current = model_output["log_probs"].values().float()
            reference = data["ref_log_probs"].values().to(current.device).float()
            mask = torch.roll(data["loss_mask"].values(), shifts=-1, dims=0).float()
            kld = kl_penalty(current, reference, "low_var_kl")
            self.step_counts += torch.stack((-(current * mask).sum(), (kld * mask).sum(), mask.sum())).double()
        return loss, metrics

    def fit(self):
        if self.total_training_steps != math.ceil(len(self.train_dataset) / 8):
            raise ValueError("D2 step count must equal one exact retained-data epoch")
        directory = Path(self.config.trainer.default_local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if self.rank == 0:
            OmegaConf.save(self.config, directory / "effective_config.yaml")
            tracker = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
            )
        meta = {
            "use_remove_padding": False,
            "use_dynamic_bsz": False,
            "max_token_len_per_gpu": 69632,
            "micro_batch_size_per_gpu": 1,
            "temperature": 1.0,
            "global_batch_size": 8,
            "pad_mode": "no_padding",
            "pad_token_id": self.model_config.tokenizer.pad_token_id,
        }
        global_step = self.resume_global_step
        expected_resume_step = self.config.trainer.expected_resume_step
        if expected_resume_step is not None and global_step != expected_resume_step:
            raise ValueError(f"Resume gate failed: expected {expected_resume_step}, got {global_step}")
        if getattr(self.config.trainer, "lr1e6_rerun", False):
            restore_constant_lr(self.engine, global_step)
        # 必须在创建迭代器之前检查；恢复的 checkpoint 可能已经位于中检点，
        # 而此前进程在写 stop 回执前退出。
        budget = self._budget()
        reason = (
            "budget"
            if budget >= 60
            else "complete"
            if global_step >= self.total_training_steps
            else "offline_evaluation"
            if global_step >= self.config.trainer.pause_at
            else None
        )
        if reason:
            self._stop(directory, global_step, reason, {"budget/gpu_h": budget}, save=False)
            return
        self.train_sampler.set_epoch(0)
        iterator = iter(self.train_dataloader)
        while global_step < self.total_training_steps:
            budget = self._budget()
            if budget >= 60:
                self._stop(directory, global_step, "budget", {"budget/gpu_h": budget})
                return
            try:
                batch = next(iterator)
            except StopIteration as error:
                raise ValueError("Dataloader ended before the declared one-epoch step count") from error
            data = tu.get_tensordict(tensor_dict=batch, non_tensor_dict=meta)
            row_ids = tu.get(data, "row_id")
            data.pop("row_id")
            lengths = self._get_batch_seqlens(data)
            tu.assign_non_tensor(data, update_lr_scheduler=True, global_token_num=NonTensorData(lengths))
            reference = data.clone()
            tu.assign_non_tensor(reference, compute_loss=False, no_lora_adapter=True)
            reference_output = self.training_client.infer_batch(reference)
            data["ref_log_probs"] = reference_output["log_probs"]
            self.step_counts = torch.zeros(3, dtype=torch.float64, device=self.device_name)
            output = self.training_client.train_batch(data)
            native_metrics = tu.get(output, "metrics")
            dist.all_reduce(self.step_counts, group=self.engine.get_data_parallel_group())
            ce_sum, kl_sum, tokens = self.step_counts.tolist()
            if tokens <= 0 or not math.isfinite(ce_sum + kl_sum):
                raise ValueError("Nonfinite token loss/KL, or no supervised tokens")
            global_step += 1
            kl = kl_sum / tokens
            row_ids_all = [None] * 8
            dist.all_gather_object(row_ids_all, row_ids, group=self.engine.get_data_parallel_group())
            metrics = {
                "train/token_loss": ce_sum / tokens,
                "train/seed_KL": kl,
                "train/response_tokens": tokens,
                "budget/gpu_h": self._budget(),
                "train/grad_norm": native_metrics["grad_norm"],
                "train/lr": native_metrics["lr"],
            }
            if not math.isfinite(float(metrics["train/grad_norm"])):
                raise ValueError("Nonfinite gradient norm; do not treat an invalid update as a valid epoch step")
            if self.rank == 0:
                with (directory / "steps.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": global_step, "rows": row_ids_all, **metrics}) + "\n")
                tracker.log(metrics, step=global_step)
                print("D2_STEP", json.dumps({"step": global_step, **metrics}), flush=True)
            del output, reference_output, reference, data
            reason = (
                "KL"
                if self.config.trainer.kl_limit is not None and kl > self.config.trainer.kl_limit
                else "budget"
                if metrics["budget/gpu_h"] >= 60
                else "complete"
                if global_step == self.total_training_steps
                else "offline_evaluation"
                if global_step == self.config.trainer.pause_at
                else None
            )
            if reason or global_step % 25 == 0:
                self._save_checkpoint(global_step)
            if reason:
                self._stop(directory, global_step, reason, metrics, save=False)
                return
        raise ValueError("Dataloader ended before the declared one-epoch step count")


def config_for(args):
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        base = compose(config_name="sft_trainer_engine")
    # 允许写入已由 native dataclass 校验的模型 override 及本任务控制字段。
    OmegaConf.set_struct(base, False)
    # 直接复制冻结 v2 的模型/优化器配置，避免第二份默认值漂移。
    launch = json.loads(args.v2_config.read_text())["actor_rollout_ref"]
    model = {key: value for key, value in launch["model"].items() if key in base.model}
    model.update(path=str(args.model), lora_rank=64, lora_alpha=128, target_modules=launch["model"]["target_modules"])
    engine = launch["actor"]["fsdp_config"]
    engine.update(
        # FSDPActorConfig.__post_init__ 在 v2 运行时用 actor.strategy 覆盖此字段。
        strategy=launch["actor"]["strategy"],
        use_dynamic_bsz=False,
        max_token_len_per_gpu=69632,
        micro_batch_size_per_gpu=1,
        infer_max_token_len_per_gpu=69632,
        infer_micro_batch_size_per_gpu=1,
        use_remove_padding=False,
        use_fused_kernels=False,
    )
    optim = dict(launch["actor"]["optim"])
    rerun = getattr(args, "lr1e6_rerun", False)
    if rerun:
        if optim["lr_scheduler_type"] != "constant":
            raise ValueError("Approved lr1e-6 rerun requires constant schedule")
        optim["lr"] = 1e-6
    return OmegaConf.merge(
        base,
        {
            "model": model,
            "engine": engine,
            "optim": optim,
            "data": {
                "train_files": str(args.targets),
                "val_files": None,
                "train_batch_size": 8,
                "micro_batch_size_per_gpu": 1,
                "use_dynamic_bsz": False,
                "max_length": 69632,
                "max_token_len_per_gpu": 69632,
                "pad_mode": "no_padding",
                "num_workers": 0,
                "custom_cls": {"path": str(Path(__file__).with_name("d2_sft_data.py")), "name": "MOSSSFTDataset"},
            },
            "trainer": {
                "project_name": "diar-d2-rft",
                "experiment_name": args.run,
                "total_epochs": 1,
                "total_training_steps": None,
                "seed": 0,
                "save_freq": 25,
                "test_freq": -1,
                "nnodes": 1,
                "n_gpus_per_node": 8,
                "default_local_dir": str(args.output),
                "default_hdfs_dir": args.remote,
                "resume_mode": "auto",
                "resume_from_path": args.resume,
                "pause_at": args.pause_at,
                "budget_file": str(args.budget),
                "kl_limit": None if rerun else 2e-2,
                "lr1e6_rerun": rerun,
                "expected_resume_step": getattr(args, "expected_resume_step", None),
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--v2-config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--pause-at", type=int, required=True)
    parser.add_argument("--expected-resume-step", type=int)
    parser.add_argument("--lr1e6-rerun", action="store_true")
    parser.add_argument("--budget", type=Path, default=Path("/root/data/d123/budget-limit.json"))
    configuration = config_for(parser.parse_args())
    initialize_global_process_group()
    try:
        D2Trainer(configuration).fit()
    finally:
        destroy_global_process_group()
