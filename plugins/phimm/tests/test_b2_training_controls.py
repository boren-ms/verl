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

"""在 CPU 上验证 B2 配方和 full-batch 生产调度。"""

import ast
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]


def load_recipe(name):
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(ROOT / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
        return compose(
            config_name=f"v2611_dev/opd2b/{name}",
            overrides=[f"hydra.searchpath=[file://{ROOT / 'verl/trainer/config'}]"],
        )


def test_b2_recipe_preserves_training_controls():
    baseline = load_recipe("rl_sc23_b2")
    assert baseline.asr.context_aware.training_source == "none"
    assert baseline.asr.context_aware.validation_source == "generated"
    assert baseline.algorithm.adv_estimator == "remax"
    assert baseline.algorithm.get("adv_baseline_override") is None
    assert baseline.asr.full_batch_actor_update and baseline.opd.mask_format_tokens
    assert not baseline.actor_rollout_ref.model.lora.merge
    assert baseline.actor_rollout_ref.model.lora_rank == 320
    assert baseline.actor_rollout_ref.model.lora_alpha == 640
    assert baseline.actor_rollout_ref.model.target_modules == (
        "model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*"
    )
    assert baseline.actor_rollout_ref.model.exclude_modules == "model.embed_tokens_extend.*"
    assert baseline.actor_rollout_ref.rollout.n == 16
    assert baseline.data.max_response_length == 768
    assert baseline.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert baseline.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    assert baseline.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 4864
    assert baseline.actor_rollout_ref.ref.log_prob_max_token_len_per_gpu == 4864
    assert baseline.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu == 4864
    assert baseline.actor_rollout_ref.actor.optim.zero_indexed_step
    assert baseline.actor_rollout_ref.actor.optim.lr_warmup_steps == 0
    assert baseline.actor_rollout_ref.actor.optim.num_cycles == 0.5
    assert sum(source.sample for source in baseline.data.mix[0].datasource) == 27690 == 65 * 426
    assert baseline.trainer.total_training_steps == 426
    assert baseline.trainer.rollout_data_dir is None


@pytest.fixture
def trainer_runtime():
    core_path = ROOT / "verl/trainer/ppo/v1/trainer_base.py"
    core = next(
        node
        for node in ast.parse(core_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer"
    )
    selected = {
        "_get_required_batch_multiple",
        "_get_actor_mini_batch_size",
        "_get_actor_loss_batch_size",
        "_update_actor",
    }
    core.body = [node for node in core.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    core.bases = []
    namespace = {
        "KVBatchMeta": object,
        "TensorDict": dict,
        "math": math,
        "is_distillation_enabled": lambda config: False,
        "rename_dict": lambda metrics, prefix: {prefix + key: value for key, value in metrics.items()},
        "reduce_metrics": lambda metrics: metrics,
        "opd_fused_old_log_prob": lambda config: False,
    }
    exec(compile(ast.Module(body=[core], type_ignores=[]), str(core_path), "exec"), namespace)
    trainer_path = ROOT / "plugins/phimm/src/recipe/phimm/agentic/trainer.py"
    mixin = next(
        node
        for node in ast.parse(trainer_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    queue_get = Mock()
    namespace.update(tq=SimpleNamespace(kv_batch_get=queue_get), defaultdict=defaultdict)
    exec(compile(ast.Module(body=[mixin], type_ignores=[]), str(trainer_path), "exec"), namespace)
    trainer_type = type("TestTrainer", (namespace["ASRTrainerMixin"], namespace["PPOTrainer"]), {})
    trainer = trainer_type()
    trainer.config = load_recipe("rl_sc23_b2")
    trainer.trainer_mode = "sync"
    trainer.parameter_sync_step = 1
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer.total_training_steps = 426
    trainer.actor_rollout_wg = SimpleNamespace(update_actor=Mock(return_value={"metrics": {"mfu": 1.0}}))
    trainer.logger = Mock()
    trainer._save_checkpoint = Mock()
    trainer._shutdown_dump_executor = Mock()
    trainer._log_rollout_data = Mock()
    return trainer, queue_get


class Batch:
    def __init__(self, real_rows, padded_rows=0):
        self.tags = [{} for _ in range(real_rows)] + [{"is_padding": True} for _ in range(padded_rows)]
        self.keys = list(range(len(self.tags)))
        self.partition_id = "train"
        self.extra_info = {}

    def __len__(self):
        return len(self.tags)


@pytest.mark.parametrize("real_rows,padded_rows", [(1792, 0), (1800, 0), (1793, 7)])
def test_full_batch_production_update_is_once_and_uses_real_denominator(trainer_runtime, real_rows, padded_rows):
    trainer, _ = trainer_runtime
    batch = Batch(real_rows, padded_rows)
    trainer._update_actor(batch, {})
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)
    assert batch.extra_info["mini_batch_size"] == len(batch)
    assert batch.extra_info["global_batch_size"] == real_rows
    assert batch.extra_info["epochs"] == 1
    assert trainer._get_required_batch_multiple(8) == 8


def test_disabled_full_batch_uses_original_sizes(trainer_runtime):
    trainer, _ = trainer_runtime
    trainer.config.asr.full_batch_actor_update = False
    batch = Batch(1800)
    trainer._update_actor(batch, {})
    assert batch.extra_info["mini_batch_size"] == batch.extra_info["global_batch_size"] == 65 * 16
    assert trainer._get_required_batch_multiple(8) == 65 * 16


@pytest.mark.parametrize("change", ["async", "critic", "epochs", "sync_step", "warmup"])
def test_full_batch_rejects_multiple_updates_or_incompatible_mode(trainer_runtime, change):
    trainer, _ = trainer_runtime
    if change == "async":
        trainer.trainer_mode = "async"
    elif change == "critic":
        trainer.use_critic = True
    elif change == "epochs":
        trainer.config.actor_rollout_ref.actor.ppo_epochs = 2
    elif change == "sync_step":
        trainer.parameter_sync_step = 2
    else:
        trainer.config.trainer.critic_warmup = 1
    with pytest.raises(ValueError, match="ASR full-batch"):
        trainer._get_actor_mini_batch_size(Batch(8))
