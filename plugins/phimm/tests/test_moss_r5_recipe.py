"""R5 recipes change only their declared ablation factor relative to RL v2."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def flatten_config(node, prefix=""):
    if not isinstance(node, dict):
        return {prefix: node}
    return {
        key: value
        for name, child in node.items()
        for key, value in flatten_config(child, f"{prefix}.{name}" if prefix else name).items()
    }


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("a1", {"asr.moss.advantage.normalize": False}),
        ("a2", {"asr.moss.advantage.mask_invalid": False}),
        (
            "a3",
            {
                "actor_rollout_ref.actor.policy_loss.loss_mode": "gspo",
                "actor_rollout_ref.actor.clip_ratio_low": 0.0003,
                "actor_rollout_ref.actor.clip_ratio_high": 0.0004,
                "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-mean",
                "critic.loss_agg_mode": "seq-mean-token-mean",
            },
        ),
        (
            "a4",
            {
                "actor_rollout_ref.model.lora_rank": 320,
                "actor_rollout_ref.model.lora_alpha": 640,
                "actor_rollout_ref.actor.optim.lr": 2.4e-6,
                "algorithm.rollout_correction.rollout_is_threshold": 5.0,
            },
        ),
    ],
)
def test_r5_resolved_factor_whitelist(monkeypatch, group, expected):
    monkeypatch.setenv("MOSS_RL_MODEL", "/seed")
    monkeypatch.setenv("MOSS_RL_DATA", "/data.jsonl")
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    root = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config/v2611_dev/moss"
    with initialize_config_dir(config_dir=str(root), version_base=None):
        baseline = flatten_config(OmegaConf.to_container(compose(config_name="window_vote_v2"), resolve=True))
        variant = flatten_config(OmegaConf.to_container(compose(config_name=f"window_vote_r5_{group}"), resolve=True))
    differences = {key: value for key, value in variant.items() if key not in baseline or value != baseline[key]}
    assert differences == expected
    assert not baseline.keys() - variant.keys()
    assert variant["actor_rollout_ref.model.lora.merge"] is True
    assert variant["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "constant"
    assert variant["trainer.test_freq"] == -1
    assert variant["trainer.val_before_train"] is False
