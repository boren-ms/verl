"""Compose S1 and its single-factor variants without loading the GPU runtime."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def load_recipe(name):
    root = Path(__file__).resolve().parents[3]
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
        return compose(
            config_name=f"v2611_dev/opd2b/{name}",
            overrides=[f"hydra.searchpath=[file://{root / 'verl/trainer/config'}]"],
        )


def test_s1_preserves_rl_v2_settings_and_limits_sources():
    config = load_recipe("rl_sc23")
    assert not config.asr.detailed_rollout_dump
    assert config.data.train_batch_size == config.data.gen_batch_size == 65
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == 65
    assert config.asr.full_batch_actor_update
    assert config.asr.rollout_monitor.enable
    assert config.asr.rollout_monitor.max_capped_segments == config.asr.rollout_monitor.patience == 10
    assert not config.asr.loopguard.enable
    assert config.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert config.actor_rollout_ref.actor.optim.lr_scheduler_type == "cosine"
    assert config.actor_rollout_ref.actor.use_kl_loss
    assert config.actor_rollout_ref.actor.kl_loss_coef == 0.001
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    assert config.actor_rollout_ref.model.lora.merge
    assert config.actor_rollout_ref.rollout.n == 16
    assert config.data.max_response_length == 768
    assert config.opd.mask_format_tokens
    assert not config.distillation.enabled
    context = config.asr.context_aware
    assert context.enable and context.max_history == 2
    assert context.training_source == context.validation_source == "generated"
    quotas = {item.name: item.sample for item in config.data.mix[0].datasource}
    assert quotas == {
        "earnings_org": 6111,
        "earnings_sc23": 5524,
        "fisher_org": 5877,
        "fisher_sc23": 5877,
        "quartr_b2_1st74_org": 2175,
        "quartr_b2_1st74_sc23": 2126,
    }
    assert sum(quotas.values()) == config.asr.expected_training_rows == 65 * 426
    assert config.asr.expected_training_steps == config.trainer.total_training_steps == 426
    assert config.trainer.test_freq == config.trainer.save_freq == 100
    assert config.trainer.rollout_data_dir.endswith("/rollout_data")
    assert config.reward_map.earnings_sc23 == config.reward_map.earnings_org == "train_formatted_identity"
    assert config.reward_map.quartr_b2_1st74_sc23 == "train_formatted_identity"
    assert config.reward_map.fisher_sc23 == config.reward_map.fisher_org == "train_librispeech"
    sources = []
    for group in config.data.train_data:
        sources.extend(list(group) if isinstance(group, list) else [group])
    assert len(sources) == 7
    assert sources[-1][0].post_process.audio_augment.seed == 45


@pytest.mark.parametrize("variant", ["f1", "f2", "f3"])
def test_variants_change_only_registered_factor(variant):
    baseline = load_recipe("rl_sc23")
    config = load_recipe(f"rl_sc23_{variant}")
    config.trainer.experiment_name = baseline.trainer.experiment_name
    if variant == "f1":
        assert config.asr.detailed_rollout_dump
        config.asr.detailed_rollout_dump = False
        assert config.asr.context_aware.training_source == "reference"
        assert config.asr.context_aware.validation_source == "generated"
        config.asr.context_aware.training_source = "generated"
    elif variant == "f2":
        assert config.asr.loopguard.enable
        config.asr.loopguard.enable = False
    else:
        assert config.trainer.resume_from_path.endswith("/opd2b_rl_v2/global_step_200")
        assert config.trainer.resume_mode == "resume_path"
        assert config.asr.reset_dataloader_on_resume
        assert config.actor_rollout_ref.actor.optim.total_training_steps == 426
        config.trainer.resume_from_path = baseline.trainer.resume_from_path
        config.trainer.resume_mode = baseline.trainer.resume_mode
        config.asr.reset_dataloader_on_resume = False
    assert OmegaConf.to_container(config, resolve=True) == OmegaConf.to_container(baseline, resolve=True)


@pytest.mark.parametrize(
    "name,enabled",
    [
        ("rl_sc23", False),
        ("rl_sc23_f2", False),
        ("rl_sc23_f1", True),
        ("rl_sc23_f6", True),
        ("rl_sc23_f2_diagnostic", True),
    ],
)
def test_detailed_dump_is_opt_in_for_each_new_run(name, enabled):
    assert load_recipe(name).asr.detailed_rollout_dump is enabled
