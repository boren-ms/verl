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
