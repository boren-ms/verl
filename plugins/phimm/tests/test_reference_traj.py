"""Reference formatting and launch-time safety requirements."""

import warnings

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.reference_traj import format_reference, validate_reference_config
from recipe.phimm.data.prompts import get_task_prompt


@pytest.mark.parametrize(
    ("style", "language", "raw", "expected"),
    [
        ("verb", "English", "Hello.", "<src=English><tgt=English>\n<VERBATIM>\nHello."),
        ("display", "English", "Hello.", "<src=English><tgt=English>\nHello."),
        ("verb", "Chinese", "你好。", "<src=Chinese><tgt=Mandarin>\n<VERBATIM>\n你好。"),
    ],
)
def test_format_reference_matches_task_output(style, language, raw, expected):
    row = {
        "prompt": [{"role": "user", "content": get_task_prompt(style=style, language=language)}],
        "extra_info": {"language": language},
        "reward_model": {"ground_truth": "not the raw reference"},
    }
    assert format_reference(raw, row, OmegaConf.create({"data": {"prompt_key": "prompt"}})) == expected


def reference_config(**overrides):
    config = {
        "data": {"train_batch_size": 64},
        "algorithm": {
            "adv_estimator": "remax",
            "use_kl_in_reward": False,
            "rollout_correction": {
                "rollout_is": "token",
                "rollout_is_batch_normalize": False,
                "rollout_rs": None,
                "bypass_mode": False,
            },
        },
        "actor_rollout_ref": {
            "actor": {
                "policy_loss": {"loss_mode": "gspo"},
                "use_kl_loss": True,
                "ppo_mini_batch_size": 64,
                "ppo_epochs": 1,
            },
            "rollout": {"n": 8, "calculate_log_probs": True, "custom": {"stop_token_ids": [101]}},
        },
        "asr": {
            "reference_trajectory": {
                "enable": True,
            }
        },
    }
    config = OmegaConf.create(config)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    return config


def test_validate_accepts_the_d_configuration():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # One actor update per step: no warning.
        validate_reference_config(reference_config())
    # Disabled reference mode never rejects anything.
    validate_reference_config(
        reference_config(**{"asr.reference_trajectory.enable": False, "algorithm.use_kl_in_reward": True})
    )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("algorithm.rollout_correction.rollout_is_batch_normalize", True, "rollout_is_batch_normalize"),
        ("algorithm.use_kl_in_reward", True, "use_kl_in_reward"),
        ("actor_rollout_ref.rollout.calculate_log_probs", False, "calculate_log_probs"),
        ("algorithm.rollout_correction.bypass_mode", True, "bypass_mode"),
        ("algorithm.rollout_correction.rollout_rs", "token", "rejection sampling"),
        ("algorithm.adv_estimator", "grpo", "remax"),
        ("actor_rollout_ref.rollout.n", 1, "n >= 2"),
        ("actor_rollout_ref.rollout.custom.stop_token_ids", [], "stop_token_ids"),
        ("ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF", "1", "VERL_FUSE_OLD_LOG_PROB_REF"),
    ],
)
def test_validate_rejects_unsupported_combinations(key, value, match):
    with pytest.raises(ValueError, match=match):
        validate_reference_config(reference_config(**{key: value}))


def test_batch_normalize_is_allowed_without_rollout_is():
    # Without IS weights there is nothing to normalize, so the flag is inert.
    validate_reference_config(
        reference_config(
            **{
                "algorithm.rollout_correction.rollout_is": None,
                "algorithm.rollout_correction.rollout_is_batch_normalize": True,
            }
        )
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("actor_rollout_ref.actor.ppo_epochs", 2), ("actor_rollout_ref.actor.ppo_mini_batch_size", 32)],
)
def test_validate_warns_on_more_than_one_update_per_step(key, value):
    with pytest.warns(UserWarning, match="2 actor updates per step"):
        validate_reference_config(reference_config(**{key: value}))
