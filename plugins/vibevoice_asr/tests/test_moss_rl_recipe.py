"""Compose the P3v3 MOSS linked-RL recipes against the main phimm base config."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(("name", "reward_mode"), [("linked_rl_main", "main"), ("linked_rl_win", "win")])
def test_moss_linked_rl_recipe_keeps_fsdp_wrap_and_micro_batch_fixes(monkeypatch, name, reward_mode):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    for key, value in {
        "MOSS_RL_MODEL": "/seed",
        "MOSS_RL_DATA": "/data.jsonl",
        "MOSS_RL_CAMPPLUS": "/campplus.pt",
    }.items():
        monkeypatch.setenv(key, value)
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    directory = Path(__file__).resolve().parents[2] / "phimm/src/recipe/phimm/config/v2611_dev/moss"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(config_name=name)

    actor = config.actor_rollout_ref.actor
    # FSDP wraps only the LLM layers (WhisperEncoderLayer units deadlock on text-only padding samples).
    assert list(actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap) == ["Qwen3DecoderLayer"]
    assert list(config.actor_rollout_ref.ref.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap) == [
        "Qwen3DecoderLayer"
    ]
    # One sequence per micro-batch without dynamic packing (entropy_from_logits OOM).
    assert actor.use_dynamic_bsz is False and actor.ppo_micro_batch_size_per_gpu == 1
    assert config.actor_rollout_ref.ref.log_prob_use_dynamic_bsz is False
    assert config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz is False
    assert config.asr.agent_loop_class == "vibevoice_asr.moss.rl_agent.MossTrajectoryAgentLoop"
    assert config.asr.moss.reward_mode == reward_mode
    assert config.algorithm.adv_estimator == "remax"
    assert config.trainer.v1.trainer_class == "vibevoice_asr.moss.rl_agent.MossTrainerSync"
