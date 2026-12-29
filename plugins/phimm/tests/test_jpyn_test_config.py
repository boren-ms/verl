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


def test_jpyntrain_opt_2400_extends_j_prime_to_2400_steps_with_locked_full_batch():
    """D_2400 continues J'@1200 to 2400 steps (<1 epoch=2483), locks full_batch=false, and uses a fresh cache root."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        j_prime = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt"), resolve=True
        )
        j_2400 = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"), resolve=True
        )
    assert j_2400["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert j_2400["asr"]["full_batch_actor_update"] is False
    assert j_2400["asr"]["expected_training_rows"] == 317878
    assert j_2400["asr"]["expected_training_steps"] == 2400
    assert j_2400["trainer"]["total_epochs"] == 1
    assert j_2400["trainer"]["total_training_steps"] == 2400
    assert j_2400["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] == 2400
    assert j_2400["trainer"]["test_freq"] == 200
    assert j_2400["trainer"]["save_freq"] == 200
    assert j_2400["trainer"]["max_actor_ckpt_to_keep"] is None
    assert j_2400["trainer"]["resume_mode"] == "resume_path"
    assert j_2400["trainer"]["resume_from_path"] == (
        "az://orngwus2cresco/data/boren/outputs/v2611/"
        "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt/global_step_1200"
    )
    assert j_2400["data"] == j_prime["data"]
    assert j_2400["reward_map"] == j_prime["reward_map"]
    flat_j, flat_2400 = _flatten_config(j_prime), _flatten_config(j_2400)
    assert flat_j.keys() == flat_2400.keys()
    changed = {key for key in flat_j if flat_j[key] != flat_2400[key]}
    expected_changed = {
        "asr.expected_training_steps",
        "asr.full_batch_actor_update",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "trainer.total_training_steps",
        "trainer.save_freq",
        "trainer.resume_mode",
        "trainer.resume_from_path",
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
        flat_2400["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_j["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )


def test_jpyntrain_opt_2400_dispclean_single_factor_vs_2400():
    """Arm B differs from D_2400 ONLY on the 6 English display jsonl paths, experiment_name, and cache root."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        arm_a = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"), resolve=True
        )
        arm_b = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400_dispclean"),
            resolve=True,
        )
    assert arm_b["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert arm_b["asr"]["full_batch_actor_update"] is False
    assert arm_b["asr"]["expected_training_rows"] == 317878
    assert arm_b["asr"]["expected_training_steps"] == 2400
    assert arm_b["trainer"]["total_training_steps"] == 2400
    assert arm_b["trainer"]["save_freq"] == 200
    assert arm_b["trainer"]["resume_mode"] == "resume_path"
    assert arm_b["trainer"]["resume_from_path"] == arm_a["trainer"]["resume_from_path"]
    assert arm_b["data"]["mix"] == arm_a["data"]["mix"]
    assert arm_b["reward_map"] == arm_a["reward_map"]
    assert arm_b["rewards"] == arm_a["rewards"]

    prefix = "az://orngwus2cresco/data/boren/data/Training/prod_jprime_dispclean_v3_20261225/"
    expected_paths = {
        "data.train_data.13.0.jsonl_paths": prefix + "earnings_org.jsonl",
        "data.train_data.13.1.jsonl_paths": prefix + "fisher_org.jsonl",
        "data.train_data.13.2.jsonl_paths": prefix + "earnings_sc23.jsonl",
        "data.train_data.13.3.jsonl_paths": prefix + "fisher_sc23.jsonl",
        "data.train_data.14.0.jsonl_paths": prefix + "quartr_b2_1st74_sc23.jsonl",
        "data.train_data.15.0.jsonl_paths": prefix + "quartr_b2_1st74_org.jsonl",
        "_split_display_train.0.jsonl_paths": prefix + "earnings_org.jsonl",
        "_split_display_train.1.jsonl_paths": prefix + "fisher_org.jsonl",
        "_split_display_train.2.jsonl_paths": prefix + "earnings_sc23.jsonl",
        "_split_display_train.3.jsonl_paths": prefix + "fisher_sc23.jsonl",
        "_quartr_b2_sc23_display_train.0.jsonl_paths": prefix + "quartr_b2_1st74_sc23.jsonl",
        "_quartr_b2_org_display_train.0.jsonl_paths": prefix + "quartr_b2_1st74_org.jsonl",
    }
    flat_a, flat_b = _flatten_config(arm_a), _flatten_config(arm_b)
    assert flat_a.keys() == flat_b.keys()
    for key, val in expected_paths.items():
        assert flat_b[key] == val
        assert flat_b[key] != flat_a[key]
    changed = {key for key in flat_a if flat_a[key] != flat_b[key]}
    expected_changed = set(expected_paths) | {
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
        flat_b["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_a["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )


def test_jpyntrain_opt_d2400_fisherclean_600_vs_d2400():
    """Iter 2 Plan R1 starts from D_2400@2400 HF, cleans ONLY Fisher display 2 sources, and locks all other controls."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        arm_a = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"), resolve=True
        )
        arm_r1 = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_fisherclean_600"),
            resolve=True,
        )

    expected_hf = (
        "az://orngwus2cresco/data/boren/outputs/v2611/"
        "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/"
    )
    assert arm_r1["actor_rollout_ref"]["model"]["path"] == expected_hf
    assert arm_r1["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["lr"] == 8e-7
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["lr_scheduler_type"] == "cosine"
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["min_lr_ratio"] == 0.1
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["lr_warmup_steps"] == 20
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["lr_warmup_steps_ratio"] == 0.0
    assert arm_r1["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] == 600
    assert arm_r1["asr"]["full_batch_actor_update"] is False
    assert arm_r1["asr"]["segment_cf"]["enable"] is False
    assert arm_r1["asr"]["segment_cf"] == arm_a["asr"]["segment_cf"]
    assert arm_r1["asr"]["expected_training_rows"] == 317878
    assert arm_r1["asr"]["expected_training_steps"] == 600
    assert arm_r1["trainer"]["nnodes"] == 2
    assert arm_r1["trainer"]["n_gpus_per_node"] == 8
    assert arm_r1["trainer"]["total_training_steps"] == 600
    assert arm_r1["trainer"]["test_freq"] == 100
    assert arm_r1["trainer"]["save_freq"] == 200
    assert arm_r1["trainer"]["max_actor_ckpt_to_keep"] is None
    assert arm_r1["trainer"]["resume_mode"] == "disable"
    assert arm_r1["trainer"]["resume_from_path"] is None
    assert arm_r1["data"]["mix"] == arm_a["data"]["mix"]
    assert arm_r1["reward_map"] == arm_a["reward_map"]
    assert arm_r1["rewards"] == arm_a["rewards"]

    # Confirm all 4 Earnings/Quartr display sources remain on original uncleaned manifests.
    orig_split = "az://orngwus2cresco/data/boren/data/Training/earnings_fl_fisher_split_20261130_v1/"
    clean_prefix = "az://orngwus2cresco/data/boren/data/Training/prod_jprime_dispclean_v3_20261225/"
    flat_a, flat_r1 = _flatten_config(arm_a), _flatten_config(arm_r1)
    assert flat_a.keys() == flat_r1.keys()
    assert flat_r1["data.train_data.13.0.jsonl_paths"] == orig_split + "earnings_org.jsonl"
    assert flat_r1["data.train_data.13.2.jsonl_paths"] == orig_split + "earnings_sc23.jsonl"
    assert flat_r1["data.train_data.14.0.jsonl_paths"] == flat_a["data.train_data.14.0.jsonl_paths"]
    assert flat_r1["data.train_data.15.0.jsonl_paths"] == flat_a["data.train_data.15.0.jsonl_paths"]

    expected_fisher_paths = {
        "data.train_data.13.1.jsonl_paths": clean_prefix + "fisher_org.jsonl",
        "data.train_data.13.3.jsonl_paths": clean_prefix + "fisher_sc23.jsonl",
        "_split_display_train.1.jsonl_paths": clean_prefix + "fisher_org.jsonl",
        "_split_display_train.3.jsonl_paths": clean_prefix + "fisher_sc23.jsonl",
    }
    for key, val in expected_fisher_paths.items():
        assert flat_r1[key] == val
        assert flat_r1[key] != flat_a[key]

    changed = {key for key in flat_a if flat_a[key] != flat_r1[key]}
    expected_changed = set(expected_fisher_paths) | {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.prometheus.served_model_name",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_warmup_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "asr.expected_training_steps",
        "trainer.total_training_steps",
        "trainer.test_freq",
        "trainer.resume_mode",
        "trainer.resume_from_path",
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
        flat_r1["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_a["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )


def _recursive_config_diff(left: object, right: object, prefix: str = "") -> dict[str, tuple[object, object]]:
    """Recursive diff covering empty dicts/lists, type changes, and list length/order."""
    diffs: dict[str, tuple[object, object]] = {}
    if type(left) is not type(right):
        diffs[prefix] = (left, right)
        return diffs
    if isinstance(left, dict):
        assert isinstance(right, dict)
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left:
                diffs[path] = ("<MISSING>", right[key])
            elif key not in right:
                diffs[path] = (left[key], "<MISSING>")
            else:
                diffs.update(_recursive_config_diff(left[key], right[key], path))
    elif isinstance(left, list):
        assert isinstance(right, list)
        if len(left) != len(right):
            diffs[prefix] = (left, right)
        else:
            for idx, (lv, rv) in enumerate(zip(left, right, strict=True)):
                path = f"{prefix}.{idx}" if prefix else str(idx)
                diffs.update(_recursive_config_diff(lv, rv, path))
    elif left != right:
        diffs[prefix] = (left, right)
    return diffs


def test_jpyntrain_opt_d2400_dispclean_v4_600_vs_d2400():
    """Iter 3 Candidate A: D_2400@2400 HF start, Earnings/Quartr v4 + Fisher v3, lr=1.6e-6, test_freq=200."""
    release_dir = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(release_dir), version_base=None):
        arm_a = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"), resolve=True
        )
        arm_v4 = OmegaConf.to_container(
            compose(config_name="remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_dispclean_v4_600"),
            resolve=True,
        )

    expected_hf = (
        "az://orngwus2cresco/data/boren/outputs/v2611/"
        "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/"
    )
    assert arm_v4["actor_rollout_ref"]["model"]["path"] == expected_hf
    assert arm_v4["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["lr"] == 1.6e-6
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["lr_scheduler_type"] == "cosine"
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["min_lr_ratio"] == 0.1
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["lr_warmup_steps"] == 20
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["lr_warmup_steps_ratio"] == 0.0
    assert arm_v4["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] == 600
    assert arm_v4["asr"]["full_batch_actor_update"] is False
    assert arm_v4["asr"]["segment_cf"]["enable"] is False
    assert arm_v4["asr"]["segment_cf"] == arm_a["asr"]["segment_cf"]
    assert arm_v4["asr"]["expected_training_rows"] == 317878
    assert arm_v4["asr"]["expected_training_steps"] == 600
    assert arm_v4["trainer"]["nnodes"] == 2
    assert arm_v4["trainer"]["n_gpus_per_node"] == 8
    assert arm_v4["trainer"]["total_training_steps"] == 600
    assert arm_v4["trainer"]["test_freq"] == 200
    assert arm_v4["trainer"]["save_freq"] == 200
    assert arm_v4["trainer"]["max_actor_ckpt_to_keep"] is None
    assert arm_v4["trainer"]["resume_mode"] == "disable"
    assert arm_v4["trainer"]["resume_from_path"] is None
    assert arm_v4["data"]["mix"] == arm_a["data"]["mix"]
    assert arm_v4["reward_map"] == arm_a["reward_map"]
    assert arm_v4["rewards"] == arm_a["rewards"]

    v4_prefix = "az://orngwus2cresco/data/boren/data/Training/prod_d2400_dispclean_v4_20261229/"
    v3_prefix = "az://orngwus2cresco/data/boren/data/Training/prod_jprime_dispclean_v3_20261225/"
    expected_display_paths = {
        "data.train_data.13.0.jsonl_paths": v4_prefix + "earnings_org.jsonl",
        "data.train_data.13.1.jsonl_paths": v3_prefix + "fisher_org.jsonl",
        "data.train_data.13.2.jsonl_paths": v4_prefix + "earnings_sc23.jsonl",
        "data.train_data.13.3.jsonl_paths": v3_prefix + "fisher_sc23.jsonl",
        "data.train_data.14.0.jsonl_paths": v4_prefix + "quartr_b2_1st74_sc23.jsonl",
        "data.train_data.15.0.jsonl_paths": v4_prefix + "quartr_b2_1st74_org.jsonl",
        "_split_display_train.0.jsonl_paths": v4_prefix + "earnings_org.jsonl",
        "_split_display_train.1.jsonl_paths": v3_prefix + "fisher_org.jsonl",
        "_split_display_train.2.jsonl_paths": v4_prefix + "earnings_sc23.jsonl",
        "_split_display_train.3.jsonl_paths": v3_prefix + "fisher_sc23.jsonl",
        "_quartr_b2_sc23_display_train.0.jsonl_paths": v4_prefix + "quartr_b2_1st74_sc23.jsonl",
        "_quartr_b2_org_display_train.0.jsonl_paths": v4_prefix + "quartr_b2_1st74_org.jsonl",
    }

    diffs = _recursive_config_diff(arm_a, arm_v4)
    for key, val in expected_display_paths.items():
        assert key in diffs, f"Missing expected display path diff: {key}"
        assert diffs[key][1] == val

    expected_changed = set(expected_display_paths) | {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.prometheus.served_model_name",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_warmup_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "asr.expected_training_steps",
        "trainer.total_training_steps",
        "trainer.resume_mode",
        "trainer.resume_from_path",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert set(diffs) == expected_changed, sorted(set(diffs) ^ expected_changed)
    assert (
        diffs["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"][1]
        != diffs["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"][0]
    )
