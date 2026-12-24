# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""jpyn_test: rui 24k + 8k as one dataset whose CER pools n_err / n_ref over both rates."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import recipe.phimm
from recipe.phimm.agentic.scoring import aggregate_error_rates

EVAL_DIR = Path(recipe.phimm.__file__).parent / "config/v2611_dev/eval"
MANIFESTS = "az://orngwus2cresco/data/boren/data/Evaluation/ja_short_replies_rui_20261221_v1/manifests/"


def test_eval_config_merges_both_rates_into_one_source():
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(EVAL_DIR), version_base=None):
        cfg = compose(config_name="eval_jpyn_test", overrides=["actor_rollout_ref.model.path=dummy"])
    (entries,) = cfg.data.val_data
    assert [entry.jsonl_paths for entry in entries] == [
        MANIFESTS + "ja_short_replies_rui_24k.jsonl",
        MANIFESTS + "ja_short_replies_rui_8k.jsonl",
    ]
    assert {entry.post_process.add_field.fields.data_source for entry in entries} == {"jpyn_test"}
    assert dict(cfg.reward_map) == {"jpyn_test": "cer_ja"}
    assert cfg.rewards.cer_ja.name == "cer_eval"


def test_pooled_cer_is_sum_of_errors_over_sum_of_references():
    # Unequal denominators: 24k 1/10 = 0.1, 8k 9/30 = 0.3. Pooled must be (1 + 9) / (10 + 30) = 0.25,
    # not the mean of the two rates (0.2).
    extra = {"n_err": [1, 9], "n_ref": [10, 30]}
    separate = aggregate_error_rates(["rui_24k", "rui_8k"], extra)
    pooled = aggregate_error_rates(["jpyn_test", "jpyn_test"], extra)
    assert separate["val-core/rui_24k/p_err/mean@1"] == 0.1
    assert separate["val-core/rui_8k/p_err/mean@1"] == 0.3
    assert pooled["val-core/jpyn_test/p_err/mean@1"] == 0.25


def _flatten_config(node, prefix=""):
    if isinstance(node, dict):
        return {k: v for key, value in node.items() for k, v in _flatten_config(value, f"{prefix}{key}.").items()}
    if isinstance(node, list):
        return {
            k: v for index, value in enumerate(node) for k, v in _flatten_config(value, f"{prefix}{index}.").items()
        }
    return {prefix[:-1]: node}


def test_jpyntrain_half_opt_changes_only_half_quota_and_run_names():
    """J'' inherits J' (incl. opt_speed full_batch_actor_update=true) and halves jpyn_train quota (12415 -> 6207)."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        j_prime = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt"), resolve=True
        )
        j_half = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_half_opt"), resolve=True
        )
    assert j_half["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert j_half["asr"]["full_batch_actor_update"] is True
    assert j_half["asr"]["expected_training_rows"] == 305462
    sources_j = j_prime["data"]["mix"][0]["datasource"]
    sources_h = j_half["data"]["mix"][0]["datasource"]
    assert len(sources_h) == 22
    assert sources_h[:20] == sources_j[:20]
    assert sources_h[20] == {"name": "jpyn_train", "sample": 6207, "shuffle": True}
    assert sources_h[21] == {"name": "jpyn_train_display", "sample": 6207, "shuffle": True}
    assert sum(entry["sample"] for entry in sources_h) == j_half["asr"]["expected_training_rows"]
    flat_j, flat_h = _flatten_config(j_prime), _flatten_config(j_half)
    assert flat_j.keys() == flat_h.keys()
    changed = {key for key in flat_j if flat_j[key] != flat_h[key]}
    expected_changed = {
        "data.mix.0.datasource.20.sample",
        "data.mix.0.datasource.21.sample",
        "asr.expected_training_rows",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert changed == expected_changed, sorted(changed ^ expected_changed)
    assert (
        flat_h["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_j["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )
