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
"""Reward fix F arm B differs from mixed_cjkchar_jpyn only in the six lang/fmt vote modes and run names."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import recipe.phimm

RELEASE_DIR = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
PARENT = "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyn"


def _flat(node, prefix=""):
    if isinstance(node, dict):
        return {k: v for key, value in node.items() for k, v in _flat(value, f"{prefix}{key}.").items()}
    if isinstance(node, list):
        return {k: v for index, value in enumerate(node) for k, v in _flat(value, f"{prefix}{index}.").items()}
    return {prefix[:-1]: node}


def _load(name):
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(RELEASE_DIR), version_base=None):
        config = compose(config_name=name, overrides=["actor_rollout_ref.model.path=dummy"])
    return _flat(OmegaConf.to_container(config, resolve=True))


def test_arm_b_changes_only_lang_fmt_votes_and_run_names():
    parent, arm_b = _load(PARENT), _load(f"{PARENT}_fF")
    assert parent.keys() == arm_b.keys()
    changed = {key for key in parent if parent[key] != arm_b[key]}
    votes = {
        f"rewards.{route}.reward_kwargs.measures.{measure}.vote"
        for route in ("train_librispeech", "train_formatted_identity", "train_aishell1_char")
        for measure in ("lang", "fmt")
    }
    assert {key: (parent[key], arm_b[key]) for key in votes} == {key: ("abs", "delta") for key in votes}
    names = changed - votes
    assert all("experiment_name" in key or key.endswith(("_dir", "VLLM_CACHE_ROOT")) for key in names), names
    assert arm_b["trainer.nnodes"] == 4
    assert arm_b["actor_rollout_ref.model.use_fused_kernels"] is False


def test_jpyntrain_fF_b020_opt_changes_only_lang_fmt_delta_beta_save_freq_and_run_names():
    """J'+F(beta=0.2) inherits opt_speed full_batch=true, sets six votes to delta and betas to 0.2, save_freq=200."""
    j_prime = _load("remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt")
    j_prime_ff = _load("remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_fF_b020_opt")
    assert j_prime.keys() == j_prime_ff.keys()
    changed = {key for key in j_prime if j_prime[key] != j_prime_ff[key]}
    votes = {
        f"rewards.{route}.reward_kwargs.measures.{measure}.vote"
        for route in ("train_librispeech", "train_formatted_identity", "train_aishell1_char")
        for measure in ("lang", "fmt")
    }
    betas = {
        f"rewards.{route}.reward_kwargs.measures.{measure}.beta"
        for route in ("train_librispeech", "train_formatted_identity", "train_aishell1_char")
        for measure in ("lang", "fmt")
    }
    assert {key: (j_prime[key], j_prime_ff[key]) for key in votes} == {key: ("abs", "delta") for key in votes}
    assert {key: (j_prime[key], j_prime_ff[key]) for key in betas} == {key: (0.05, 0.2) for key in betas}
    expected_extra = {
        "trainer.save_freq",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert changed == votes | betas | expected_extra, sorted(changed ^ (votes | betas | expected_extra))
    assert j_prime_ff["asr.full_batch_actor_update"] is True
    assert j_prime_ff["trainer.save_freq"] == 200
    assert j_prime_ff["trainer.test_freq"] == 200
    assert j_prime_ff["trainer.nnodes"] == 2
    assert j_prime_ff["trainer.total_training_steps"] == 1200
    assert j_prime_ff["asr.expected_training_rows"] == 317878
    assert j_prime_ff["actor_rollout_ref.model.use_fused_kernels"] is False
    # Verify every active training source maps to one of the three updated routes.
    with initialize_config_dir(config_dir=str(RELEASE_DIR), version_base=None):
        cfg = OmegaConf.to_container(
            compose(
                config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_fF_b020_opt",
                overrides=["actor_rollout_ref.model.path=dummy"],
            ),
            resolve=True,
        )
    active_routes = {cfg["reward_map"][src["name"]] for src in cfg["data"]["mix"][0]["datasource"]}
    assert active_routes == {"train_librispeech", "train_formatted_identity", "train_aishell1_char"}
    assert cfg["reward_map"]["jpyn_train"] == "train_aishell1_char"
    assert cfg["reward_map"]["jpyn_train_display"] == "train_aishell1_char"
    for route in active_routes:
        measures = cfg["rewards"][route]["reward_kwargs"]["measures"]
        assert measures["lang"]["vote"] == "delta" and measures["lang"]["beta"] == 0.2
        assert measures["fmt"]["vote"] == "delta" and measures["fmt"]["beta"] == 0.2


def test_jpyntrain_fF_b005_opt_is_single_factor_plan_f_with_locked_full_batch():
    """J'+F(beta=0.05) locks full_batch=false, changes only the six lang/fmt votes, save_freq=200, and run names."""
    j_prime = _load("remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt")
    j_prime_ff = _load("remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_fF_b005_opt")
    assert j_prime.keys() == j_prime_ff.keys()
    changed = {key for key in j_prime if j_prime[key] != j_prime_ff[key]}
    votes = {
        f"rewards.{route}.reward_kwargs.measures.{measure}.vote"
        for route in ("train_librispeech", "train_formatted_identity", "train_aishell1_char")
        for measure in ("lang", "fmt")
    }
    assert {key: (j_prime[key], j_prime_ff[key]) for key in votes} == {key: ("abs", "delta") for key in votes}
    expected_extra = {
        "asr.full_batch_actor_update",
        "trainer.save_freq",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert changed == votes | expected_extra, sorted(changed ^ (votes | expected_extra))
    assert j_prime_ff["asr.full_batch_actor_update"] is False
    assert j_prime_ff["trainer.save_freq"] == 200
    assert j_prime_ff["trainer.test_freq"] == 200
    assert j_prime_ff["trainer.nnodes"] == 2
    assert j_prime_ff["trainer.total_training_steps"] == 1200
    assert j_prime_ff["asr.expected_training_rows"] == 317878
    assert j_prime_ff["actor_rollout_ref.model.use_fused_kernels"] is False
    # Verify every active training source maps to one of the three updated routes.
    with initialize_config_dir(config_dir=str(RELEASE_DIR), version_base=None):
        cfg = OmegaConf.to_container(
            compose(
                config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_fF_b005_opt",
                overrides=["actor_rollout_ref.model.path=dummy"],
            ),
            resolve=True,
        )
    active_routes = {cfg["reward_map"][src["name"]] for src in cfg["data"]["mix"][0]["datasource"]}
    assert active_routes == {"train_librispeech", "train_formatted_identity", "train_aishell1_char"}
    assert len(cfg["data"]["mix"][0]["datasource"]) == 22
    assert cfg["reward_map"]["jpyn_train"] == "train_aishell1_char"
    assert cfg["reward_map"]["jpyn_train_display"] == "train_aishell1_char"
    for route in active_routes:
        measures = cfg["rewards"][route]["reward_kwargs"]["measures"]
        assert measures["lang"]["vote"] == "delta" and measures["lang"]["beta"] == 0.05
        assert measures["fmt"]["vote"] == "delta" and measures["fmt"]["beta"] == 0.05
