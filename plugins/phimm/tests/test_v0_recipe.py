# Copyright 2026 Individual Contributor: Bo Ren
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

"""Check the retained v0 data budget, CLI overrides and segment scoring."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from recipe.phimm.reward.asr_eval import openasr_en_eval
from recipe.phimm.reward.asr_vote import compute_score


@pytest.fixture
def config():
    import recipe.phimm

    directory = Path(recipe.phimm.__file__).parent / "config/v2611_dev/earnings/prompt_ctx"
    name = "remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        return compose(config_name=name)


def response(text):
    return f"<src=English><tgt=English>\n<verbatim>{text}</verbatim>"


def test_training_budget_and_reward_routes(config):
    assert config.trainer.nnodes * config.trainer.n_gpus_per_node == 32
    assert config.data.train_batch_size == 256
    assert config.asr.expected_training_rows == 533110
    assert sum(row.sample for row in config.data.mix[0].datasource) == 533110
    assert config.trainer.total_training_steps == config.asr.expected_training_steps == 533110 // 256
    assert config.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    assert config.algorithm.adv_estimator == "remax"
    assert config.actor_rollout_ref.rollout.n == 8
    assert config.asr.context_aware.max_history == 2
    assert config.asr.context_aware.training_source == config.asr.context_aware.validation_source == "generated"
    assert set(config.rewards) == {"train_librispeech", "val_openasr_en"}
    sources = [*config.data.train_data, *config.data.val_data[0]]
    assert len(sources) == 5
    assert {row.post_process.add_field.fields.data_source for row in sources} == set(config.reward_map)
    assert {config.reward_map[row.post_process.add_field.fields.data_source] for row in sources} == set(config.rewards)
    assert not any(key.startswith("_") for key in config)
    assert config.data.max_model_length == 4864


def test_batch_override_keeps_minibatch_interpolation_live(config):
    config.data.train_batch_size = 128
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == 128
    assert config.data.gen_batch_size == 128


def test_reward_uses_shared_greedy_baseline_for_joint_segment_text(config):
    options = OmegaConf.to_container(config.rewards.train_librispeech.reward_kwargs, resolve=True)
    baseline = compute_score(response("hello"), "hello world", extra_info={"language": "English"}, **options)
    result = compute_score(
        [response("hello"), response("world")],
        "hello world",
        extra_info={"language": "English", "greedy_reward": baseline},
        **options,
    )
    assert baseline["score"] == 0
    assert result["word"] == result["char"] == 1
    assert result["d_word"] > 0
    assert result["v_word"] == result["d_word"]
    assert result["v_lang"] == result["v_fmt"] == 1
    assert result["score"] > 0


def test_validation_counts_parent_text_and_keywords_across_segments():
    extra = {"language": "English", "keywords": ["hello world"]}
    full = openasr_en_eval([response("hello"), response("world")], "hello world", extra_info=extra)
    assert (full["n_err"], full["n_ref"], full["nb_err"], full["nb_ref"]) == (0, 2, 0, 2)
    incomplete = openasr_en_eval([response("hello"), ""], "hello world", extra_info=extra)
    assert incomplete["score"] == 0.5
    assert (incomplete["n_err"], incomplete["n_ref"]) == (1, 2)
