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
"""Validate union metric coverage and preserve the scoped TER/EER presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


@pytest.fixture
def compose_recipe():
    import recipe.phimm

    directory = Path(recipe.phimm.__file__).parent / "config/v2611_dev"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)

    def load(kind, name, overrides):
        with initialize_config_dir(config_dir=str(directory / kind), version_base=None):
            return compose(config_name=name, overrides=list(overrides))

    return load


@pytest.mark.parametrize(
    "name,sources,entity_sources",
    [
        (
            "eval_enus_dtest",
            ["conversation", "meetings", "product", "shiproom", "dictation", "banking", "medical"],
            {"banking", "medical", "meetings", "product", "shiproom"},
        ),
        ("eval_enus_ter", ["conversation", "meetings", "product", "shiproom", "dictation"], set()),
        ("eval_enus_ter_missing", ["conversation", "dictation"], set()),
        (
            "eval_enus_eer",
            ["banking", "medical", "shiproom", "product", "meetings"],
            {"banking", "medical", "meetings", "product", "shiproom"},
        ),
    ],
)
def test_enus_dtest_union_and_subset_metric_coverage(compose_recipe, name, sources, entity_sources):
    """The combined preset deduplicates shared data without expanding TER-only jobs."""
    config = compose_recipe(kind="eval", name=name, overrides=["asr.context_aware.chain_size=2"])
    OmegaConf.resolve(config)
    datasets = [dataset for group in config.data.val_data for dataset in group]
    actual = [dataset.post_process.add_field.fields.data_source for dataset in datasets]
    assert actual == sources
    assert len({dataset.jsonl_paths for dataset in datasets}) == len(sources)
    for dataset, source in zip(datasets, sources, strict=True):
        assert dict(dataset.add_task_info) == {"style": "display", "language": "English", "lang_hint": True}
        assert "audio_path" in dataset.post_process.verl_format.extra_keys
        assert "entity_transcription" in dataset.post_process.verl_format.extra_keys
        reward = config.rewards[config.reward_map[source]]
        assert reward.path == "recipe/phimm/reward/asr_inhouse_measure.py"
        assert reward.name == "eval_score"
        assert reward.reward_kwargs.locale == "en-us"
        assert reward.reward_kwargs.compute_eer == (source in entity_sources)
        if source in entity_sources:
            assert reward.reward_kwargs.strict_eer
            assert reward.reward_kwargs.eer_reference == "display"
            assert reward.reward_kwargs.eer_mode == "nondisfluency"
    assert config.trainer.val_only and config.trainer.resume_mode == "disable"
    assert config.asr.context_aware.chain_size == 2
