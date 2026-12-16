from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


@pytest.mark.parametrize("suite", ["eer", "openlong"])
@pytest.mark.parametrize(("condition", "selector"), [("b1_legacy", None), ("b2_r4", "r4"), ("b3_r6", "r6")])
def test_bias_eval_configs(suite, condition, selector):
    root = Path(__file__).parents[1] / "src/recipe/phimm/config/v2611_dev/eval"
    OmegaConf.register_new_resolver("eval", lambda expression: eval(expression, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root), version_base=None):
        config = compose(config_name=f"eval_{suite}_bias_{condition}")
    context = config.asr.context_aware
    assert context.mode == "bias"
    assert context.max_history == context.max_terms == 1000
    assert context.chain_size == -1
    assert context.validation_source == "generated"
    assert context.get("bias_selector") == selector
    assert config.data.max_prompt_length == config.actor_rollout_ref.rollout.prompt_length == 4096
    assert config.trainer.val_only and config.trainer.resume_mode == "disable"
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert len(config.data.val_data) == 1
    assert len(config.data.val_data[0]) == (5 if suite == "eer" else 3)


@pytest.mark.parametrize(("condition", "bias_format"), [("c1_r6w", "verl"), ("c2_r6w_moe", "moe")])
def test_r6w_eval_configs_only_change_requested_conditions(condition, bias_format, monkeypatch):
    monkeypatch.setenv("NLTK_DATA", "/tmp/runtime/nltk_data")
    monkeypatch.setenv("PYTHONPATH", "/tmp/runtime/deps")
    root = Path(__file__).parents[1] / "src/recipe/phimm/config/v2611_dev/eval"
    OmegaConf.register_new_resolver("eval", lambda expression: eval(expression, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root), version_base=None):
        baseline = compose(config_name="eval_eer_bias_b2_r4")
        current = compose(config_name=f"eval_eer_bias_{condition}")
    assert current.asr.context_aware.bias_selector == "r6w"
    assert current.asr.context_aware.bias_format == bias_format
    assert current.asr.context_aware.max_history == current.asr.context_aware.max_terms == 1000
    assert current.asr.context_aware.chain_size == -1
    assert current.asr.context_aware.validation_source == "generated"
    assert current.data.max_prompt_length == current.actor_rollout_ref.rollout.prompt_length == 4096
    assert current.trainer.val_only and current.trainer.resume_mode == "disable"
    assert current.actor_rollout_ref.model.path.endswith("global_step_1826/hf_export")
    current.asr.context_aware.bias_selector = baseline.asr.context_aware.bias_selector
    del current.asr.context_aware.bias_format
    current.trainer.experiment_name = baseline.trainer.experiment_name
    assert OmegaConf.to_container(current, resolve=True) == OmegaConf.to_container(baseline, resolve=True)
