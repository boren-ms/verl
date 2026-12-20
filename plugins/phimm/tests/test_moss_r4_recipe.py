"""Resolved-key audit for R4 against v2 and the production mixed algorithm."""

import json
import re
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "plugins/phimm/src/recipe/phimm/config"


def load_recipe(name, monkeypatch):
    monkeypatch.setenv("MOSS_RL_MODEL", "/models/moss-seed")
    monkeypatch.setenv("MOSS_RL_DATA", "/data/train.win600.v2.jsonl")
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    trainer_config = ROOT / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        config = compose(
            config_name=name,
            overrides=[f"hydra.searchpath=[file://{trainer_config}]"],
        )
    return OmegaConf.to_container(config, resolve=True)


def flatten(value, prefix=""):
    if not isinstance(value, dict):
        return {prefix: value}
    result = {}
    for key, child in value.items():
        result.update(flatten(child, f"{prefix}.{key}" if prefix else key))
    return result


def differences(baseline, candidate):
    left, right = flatten(baseline), flatten(candidate)
    return {
        key: [left.get(key), right.get(key)] for key in left.keys() | right.keys() if left.get(key) != right.get(key)
    }


def test_g1_changes_only_explicit_recipe_keys(monkeypatch):
    baseline = load_recipe("v2611_dev/moss/window_vote_v2", monkeypatch)
    candidate = load_recipe("v2611_dev/moss/window_vote_r4_g1", monkeypatch)
    changed = differences(baseline, candidate)
    expected = {
        "actor_rollout_ref.model.lora_rank",
        "actor_rollout_ref.model.lora_alpha",
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.actor.clip_ratio_low",
        "actor_rollout_ref.actor.clip_ratio_high",
        "actor_rollout_ref.actor.loss_agg_mode",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.min_lr_ratio",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "algorithm.rollout_correction.rollout_is_threshold",
        "asr.moss.advantage.mode",
        "critic.loss_agg_mode",
        "trainer.total_training_steps",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
    }
    assert set(changed) == expected, json.dumps(changed, indent=2)


def test_g4_scope_rate_and_runtime_diff_only(monkeypatch):
    baseline = load_recipe("v2611_dev/moss/window_vote_r4_g1", monkeypatch)
    candidate = load_recipe("v2611_dev/moss/window_vote_r4_g4", monkeypatch)
    changed = differences(baseline, candidate)
    expected = {
        "actor_rollout_ref.model.lora_rank",
        "actor_rollout_ref.model.lora_alpha",
        "actor_rollout_ref.model.freeze_modules",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.fsdp_config.defer_grad_sync",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "trainer.max_actor_ckpt_to_keep",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
    }
    assert set(changed) == expected, json.dumps(changed, indent=2)


@pytest.mark.parametrize("arm", ["g1", "g4"])
def test_prod_algorithm_and_owner_deviations(monkeypatch, arm):
    production = load_recipe("v2611_dev/v2_release/remax_v2s3a_v4a_mixed", monkeypatch)
    candidate = load_recipe(f"v2611_dev/moss/window_vote_r4_{arm}", monkeypatch)
    assert candidate["algorithm"] == production["algorithm"]
    model = candidate["actor_rollout_ref"]["model"]
    assert model["lora_rank"] == (320 if arm == "g1" else 0)
    assert model["lora_alpha"] == (640 if arm == "g1" else 0)
    assert model["lora"]["merge"] is True
    actor = candidate["actor_rollout_ref"]["actor"]
    prod_actor = production["actor_rollout_ref"]["actor"]
    for key in (
        "policy_loss",
        "clip_ratio",
        "clip_ratio_low",
        "clip_ratio_high",
        "clip_ratio_c",
        "loss_agg_mode",
        "entropy_coeff",
        "use_kl_loss",
        "kl_loss_coef",
        "kl_loss_type",
        "ppo_epochs",
        "shuffle",
        "grad_clip",
    ):
        assert actor[key] == prod_actor[key], key
    optimizer = actor["optim"]
    for key, value in prod_actor["optim"].items():
        if key not in {"lr", "lr_scheduler_type", "total_training_steps"}:
            assert optimizer[key] == value, key
    assert optimizer["lr"] == (2.4e-6 if arm == "g1" else 2.4e-7)
    assert optimizer["lr_scheduler_type"] == "constant"
    assert optimizer["lr_warmup_steps"] == 0
    assert optimizer["total_training_steps"] == 221
    assert candidate["trainer"]["total_training_steps"] == candidate["asr"]["expected_training_steps"] == 221
    assert candidate["data"]["train_batch_size"] == 8
    assert candidate["data"]["seed"] == candidate["actor_rollout_ref"]["rollout"]["seed"] == 0
    assert candidate["actor_rollout_ref"]["rollout"]["n"] == 8
    assert candidate["asr"]["moss"]["advantage"]["mode"] is None
    assert actor["use_dynamic_bsz"] is False


def test_g4_freezes_only_moss_non_decoder_modules(monkeypatch):
    from torch import nn
    from transformers import Qwen3Config, Qwen3Model

    from verl.workers.engine.fsdp.transformer_impl import freeze_parameters

    candidate = load_recipe("v2611_dev/moss/window_vote_r4_g4", monkeypatch)
    patterns = candidate["actor_rollout_ref"]["model"]["freeze_modules"]
    assert patterns == [
        r"(?:model\.language_model\.embed_tokens|lm_head)(?:\.|$)",
        r"model\.whisper_encoder(?:\.|$)",
        r"model\.vq_adaptor(?:\.|$)",
    ]
    module = nn.Module()
    module.model = nn.Module()
    module.model.language_model = Qwen3Model(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    module.model.whisper_encoder = nn.Sequential(nn.Linear(16, 16))
    module.model.vq_adaptor = nn.Sequential(nn.Linear(16, 16))
    module.lm_head = nn.Linear(16, 32, bias=False)
    module.lm_head.weight = module.model.language_model.embed_tokens.weight
    names = dict(module.named_parameters())
    expected_trainable = {
        name for name in names if name.startswith(("model.language_model.layers.", "model.language_model.norm."))
    }
    assert expected_trainable
    counts = freeze_parameters(module, patterns)
    assert {name for name, parameter in module.named_parameters() if parameter.requires_grad} == expected_trainable
    assert counts["trainable"] == sum(names[name].numel() for name in expected_trainable)
    assert module.lm_head.weight is module.model.language_model.embed_tokens.weight
    assert not module.lm_head.weight.requires_grad
    for name in (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.whisper_encoder.0.weight",
        "model.vq_adaptor.0.weight",
    ):
        assert any(re.match(pattern, name) for pattern in patterns), name
