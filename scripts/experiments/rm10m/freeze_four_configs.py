# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bo Ren

"""只读四组recipe，冻结effective配置并核验dur30对照只有授权差异。"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml
from compose_configs import CFG, REPO, differences
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

PAIR_ALLOWED = {
    "asr.segment_cf.duration_scale_cap",
    "trainer.experiment_name",
    "trainer.default_local_dir",
    "trainer.default_hdfs_dir",
    "trainer.validation_data_dir",
    "asr.validation_remote_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
    "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    OmegaConf.register_new_resolver("eval", lambda value: eval(value, {"__builtins__": {}}, {}), replace=True)
    configs = {}
    for k in (10, 20):
        for suffix in ("", "_dur30"):
            name = f"K{k}" + ("-dur30" if suffix else "")
            with initialize_config_dir(config_dir=str(CFG), version_base=None):
                composed = compose(
                    config_name=f"v2611_dev/experiments/rm10m_k{k}{suffix}",
                    overrides=["hydra.searchpath=[file://" + str(REPO / "verl/trainer/config") + "]"],
                )
            current = OmegaConf.to_container(composed, resolve=True)
            cf = current["asr"]["segment_cf"]
            assert cf["duration_scale_cap"] == (30 if suffix else None)
            assert cf["alpha"] == 0 and cf["beta"] == 1 and cf["timeout_seconds"] == 1800
            assert current["actor_rollout_ref"]["rollout"]["agent"]["num_workers"] == 64
            assert current["asr"]["full_batch_actor_update"] is True
            assert current["data"]["train_batch_size"] == 128
            assert current["actor_rollout_ref"]["rollout"]["n"] == 8
            assert current["trainer"]["total_training_steps"] == 1367 and current["trainer"]["test_freq"] == 200
            env_vars = current["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            assert env_vars["ASR_PREPROCESS_CACHE"] == "1"
            assert env_vars["ASR_PREPROCESS_CACHE_SIZE"] == "128"
            assert env_vars["TOKENIZERS_PARALLELISM"] == "false"
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
                assert env_vars[variable] == "1", variable
            configs[name] = current
            path = args.output / f"{name}-effective.yaml"
            path.write_text(yaml.safe_dump(current, sort_keys=True, allow_unicode=True))
            old = yaml.safe_load((args.reference_root / f"K{k}-reference.yaml").read_text())
            (args.output / f"{name}-vs-reference-diff.json").write_text(
                json.dumps({"leaf_key_differences": differences(old, current)}, ensure_ascii=False, indent=2)
            )
            smoke = copy.deepcopy(current)
            smoke["trainer"].update(total_training_steps=20, save_freq=-1, test_freq=-1, val_before_train=False)
            smoke["asr"]["expected_training_steps"] = 20
            run = current["trainer"]["experiment_name"] + "-smoke-r3"
            smoke["trainer"].update(
                experiment_name=run,
                default_local_dir=f"/root/checkpoints/v2611/{run}",
                default_hdfs_dir=f"az://orngwus2cresco/data/boren/outputs/v2611/{run}",
            )
            smoke["trainer"]["validation_data_dir"] = smoke["trainer"]["default_local_dir"] + "/val_data_gen"
            smoke["asr"]["validation_remote_dir"] = smoke["trainer"]["default_hdfs_dir"] + "/val_data_gen"
            smoke["actor_rollout_ref"]["rollout"]["trace"]["experiment_name"] = run
            smoke["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["VLLM_CACHE_ROOT"] = (
                f"/root/.cache/vllm-rm10m-{name.lower()}-smoke-r3-20261225"
            )
            (args.output / f"{name}-smoke.yaml").write_text(yaml.safe_dump(smoke, sort_keys=True, allow_unicode=True))
    report = {"status": "仅冻结待审批，未启动GPU", "pairs": {}, "sha256": {}}
    assert (
        len({c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["VLLM_CACHE_ROOT"] for c in configs.values()}) == 4
    )
    for k in (10, 20):
        diff = differences(configs[f"K{k}"], configs[f"K{k}-dur30"])
        assert {d["key"] for d in diff} <= PAIR_ALLOWED, diff
        report["pairs"][f"K{k}→K{k}-dur30"] = diff
    for path in args.output.glob("*.yaml"):
        report["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "four-config-preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
