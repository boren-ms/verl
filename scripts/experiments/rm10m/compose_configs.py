"""沿用 rmL 数据配额，展开最新默认配置，并保存完整逐叶键差异。"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
CFG = REPO / "plugins/phimm/src/recipe/phimm/config"
OLD_URI = "random_merge_long_segcf_20261218_v1/"
NEW_URI = "random_merge_10m_segcf_20261225_v1/"


def flatten(value, prefix=""):
    if isinstance(value, dict) and value:
        return {
            key: leaf
            for name, child in value.items()
            for key, leaf in flatten(child, f"{prefix}.{name}" if prefix else name).items()
        }
    if isinstance(value, list) and value:
        return {
            key: leaf for index, child in enumerate(value) for key, leaf in flatten(child, f"{prefix}[{index}]").items()
        }
    return {prefix: value}


def differences(before, after):
    left, right = flatten(before), flatten(after)
    return [
        {"key": key, "old": left.get(key, "<missing>"), "new": right.get(key, "<missing>")}
        for key in sorted(left.keys() | right.keys())
        if left.get(key, "<missing>") != right.get(key, "<missing>")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    OmegaConf.register_new_resolver("eval", lambda value: eval(value, {"__builtins__": {}}, {}), replace=True)
    for count in (10, 20):
        reference = args.reference_root / f"rml{count}.yaml"
        old = yaml.safe_load(reference.read_text())
        run = f"RM10M-K{count}-20261225"
        train_data = json.loads(json.dumps(old["data"]["train_data"]).replace(OLD_URI, NEW_URI))
        recipe = {
            "defaults": [
                "/v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx@_global_",
                "_self_",
            ],
            "data": {"train_data": train_data, "mix": copy.deepcopy(old["data"]["mix"]), "train_batch_size": 128},
            "reward_map": {name: reward for name, reward in old["reward_map"].items() if f"rmlrs{count}" in name},
            "asr": {
                "full_batch_actor_update": True,
                "segment_cf": {
                    "enable": True,
                    "alpha": 0.0,
                    "beta": 1.0,
                    "duration_scale_cap": None,
                    "timeout_seconds": 1800.0,
                },
                "expected_training_rows": 175056,
                "expected_training_steps": 1367,
            },
            "trainer": {
                "experiment_name": run,
                "project_name": "v2611",
                "nnodes": 1,
                "n_gpus_per_node": 8,
                "total_epochs": 1,
                "total_training_steps": 1367,
                "test_freq": 200,
                "save_freq": 100,
                "resume_mode": "disable",
                "val_before_train": False,
                "default_local_dir": f"/root/checkpoints/v2611/{run}",
                "default_hdfs_dir": f"az://orngwus2cresco/data/boren/outputs/v2611/{run}",
            },
            "actor_rollout_ref": {"rollout": {"agent": {"num_workers": 64}}},
            "ray_kwargs": {
                "ray_init": {
                    "runtime_env": {
                        "env_vars": {
                            "ASR_PREPROCESS_CACHE": "1",
                            "ASR_PREPROCESS_CACHE_SIZE": "128",
                            "VLLM_CACHE_ROOT": f"/root/.cache/vllm-rm10m-k{count}-formal-20261225",
                            "TOKENIZERS_PARALLELISM": "false",
                            "OMP_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                            "RAYON_NUM_THREADS": "1",
                        }
                    }
                }
            },
        }
        path = CFG / "v2611_dev/experiments" / f"rm10m_k{count}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# @package _global_\n" + yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))
        with initialize_config_dir(config_dir=str(CFG), version_base=None):
            composed = compose(
                config_name=f"v2611_dev/experiments/rm10m_k{count}",
                overrides=["hydra.searchpath=[file://" + str(REPO / "verl/trainer/config") + "]"],
            )
        current = OmegaConf.to_container(composed, resolve=True)
        assert current["actor_rollout_ref"]["model"]["lora"]["merge"] is True
        assert "in_proj_qkv" not in current["actor_rollout_ref"]["model"]["target_modules"]
        assert current["asr"]["full_batch_actor_update"] is True
        assert current["asr"]["segment_cf"]["alpha"] == 0 and current["asr"]["segment_cf"]["beta"] == 1
        assert current["data"]["train_batch_size"] == 128
        assert current["trainer"]["total_training_steps"] == 1367
        for label, config in [("reference", old), ("effective", current)]:
            (args.output / f"K{count}-{label}.yaml").write_text(
                yaml.safe_dump(config, sort_keys=True, allow_unicode=True)
            )
        smoke = copy.deepcopy(current)
        smoke["trainer"].update(total_training_steps=20, save_freq=-1, test_freq=-1, val_before_train=False)
        smoke["asr"]["expected_training_steps"] = 20
        smoke["trainer"]["experiment_name"] += "-smoke"
        smoke_run = smoke["trainer"]["experiment_name"]
        smoke["trainer"]["default_local_dir"] = f"/root/checkpoints/v2611/{smoke_run}"
        smoke["trainer"]["default_hdfs_dir"] = f"az://orngwus2cresco/data/boren/outputs/v2611/{smoke_run}"
        smoke["trainer"]["validation_data_dir"] = smoke["trainer"]["default_local_dir"] + "/val_data_gen"
        smoke["asr"]["validation_remote_dir"] = smoke["trainer"]["default_hdfs_dir"] + "/val_data_gen"
        smoke["actor_rollout_ref"]["rollout"]["trace"]["experiment_name"] = smoke_run
        smoke["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["VLLM_CACHE_ROOT"] = (
            f"/root/.cache/vllm-rm10m-k{count}-smoke-20261225"
        )
        (args.output / f"K{count}-smoke.yaml").write_text(yaml.safe_dump(smoke, sort_keys=True, allow_unicode=True))
        difference = differences(old, current)
        (args.output / f"K{count}-diff.json").write_text(
            json.dumps(
                {
                    "reference_path": str(reference),
                    "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
                    "leaf_key_differences": difference,
                    "smoke_differences": differences(current, smoke),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"K{count}：{len(difference)} 个逐叶键差异。")


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
