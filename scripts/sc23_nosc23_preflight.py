"""研究线：在独立远程节点核验无 sc23 配置、完整起点和八卡就绪。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import blobfile as bf
from omegaconf import OmegaConf


CONFIG = "remax_2611s3a_org_only_v2d_eurs_domain_segalign"
JOB = CONFIG + "_20261214"
ROOT = Path("/root/sc23-ablation-nosc23")
EXPECTED_MD5 = "c086d7bd37153821ce4e032af10fc315"


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    command = [sys.executable, "-m", "recipe.phimm.main_asr_remax", "--config-path",
               "config/v2611_dev/earnings/prompt_ctx", "--cfg", "job", "--resolve", "--config-name"]
    candidate_text = subprocess.check_output(command + [CONFIG], text=True)
    baseline_text = subprocess.check_output(command + ["remax_2611s3a_org_sc23_v2d_eurs",
        "trainer.nnodes=1", "trainer.total_epochs=1", "trainer.total_training_steps=1367",
        "asr.expected_training_steps=1367",
        "trainer.experiment_name=remax_2611s3a_org_sc23_v2d_eurs_sc23_baseline_20261214"], text=True)
    candidate = OmegaConf.to_container(OmegaConf.create(candidate_text), resolve=True)
    baseline = OmegaConf.to_container(OmegaConf.create(baseline_text), resolve=True)
    assert candidate["actor_rollout_ref"]["model"] == baseline["actor_rollout_ref"]["model"]
    assert candidate["algorithm"] == baseline["algorithm"]
    assert candidate["rewards"] == baseline["rewards"]
    assert candidate["asr"]["context_aware"] == baseline["asr"]["context_aware"]
    assert candidate["data"]["val_data"] == baseline["data"]["val_data"]
    assert candidate["data"]["train_batch_size"] == candidate["data"]["gen_batch_size"] == 204
    assert candidate["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 128
    assert candidate["actor_rollout_ref"]["actor"]["optim"]["lr"] == 2.4e-6
    assert candidate["actor_rollout_ref"]["rollout"]["n"] == 8
    assert candidate["trainer"]["experiment_name"] == JOB
    assert candidate["trainer"]["nnodes"] == 1 and candidate["trainer"]["n_gpus_per_node"] == 8
    assert candidate["trainer"]["total_training_steps"] == candidate["asr"]["expected_training_steps"] == 1367
    assert candidate["reward_map"] == {key: value for key, value in baseline["reward_map"].items()
                                       if not key.endswith("_sc23")}
    groups = candidate["data"]["train_data"]
    sources = {manifest["post_process"]["add_field"]["fields"]["data_source"]
               for group in groups for manifest in (group if isinstance(group, list) else [group])}
    assert sources == {entry["name"] for entry in candidate["data"]["mix"][0]["datasource"]}
    assert not any("sc23" in source for source in sources)
    assert sum(entry["sample"] for entry in candidate["data"]["mix"][0]["datasource"]) == 278968
    assert candidate["_fl_org_only_train"][0] == baseline["_split_fl_train"][0]
    (ROOT / "train-effective-config.yaml").write_text(candidate_text)
    (ROOT / "paired-baseline-effective-config.yaml").write_text(baseline_text)
    differences = []

    def compare(left, right, prefix=""):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                compare(left.get(key), right.get(key), f"{prefix}.{key}" if prefix else key)
        elif left != right:
            differences.append({"key": prefix, "A": left, "B": right})

    compare(baseline, candidate)
    (ROOT / "config-diff.json").write_text(json.dumps(differences, ensure_ascii=False, indent=2) + "\n")
    base = candidate["actor_rollout_ref"]["model"]["path"]
    metadata = bf.stat(base + "model.safetensors")
    assert metadata.md5 == EXPECTED_MD5 and metadata.size == 21079463336
    namespace = candidate["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["VERL_REMOTE_CACHE_NAMESPACE"]
    identity = hashlib.sha256(f"{namespace}\n{base}".encode()).hexdigest()
    cache = Path.home() / ".blobfile/verl-azure" / identity / "qwen_hf"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        staging = cache.parent / "sc23-nosc23-staging"
        staging.mkdir(exist_ok=True)
        subprocess.run(["bbb", "sync", "--concurrency", "8", base, str(staging) + "/"],
                       check=True, timeout=1800)
        assert md5_file(staging / "model.safetensors") == EXPECTED_MD5
        os.replace(staging, cache)
    observed_md5 = md5_file(cache / "model.safetensors")
    assert observed_md5 == EXPECTED_MD5
    assert (cache / "model.safetensors").stat().st_size == metadata.size
    receipt = {"研究线": "sc23-ablation", "配置起点": base, "实际来源": base,
               "verified_md5": observed_md5, "original_blob_md5": metadata.md5,
               "cache_namespace": namespace, "cache": str(cache), "bytes": metadata.size,
               "complete": True, "说明": "只用原起点，不用其他模型的5a083修复副本"}
    (ROOT / "base-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
