"""只解析配置并生成差异和必要的启动覆盖项；绝不提交训练任务。"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG = "v2611_dev/earnings/prompt_ctx/remax_2611s3a_b2_2nd33_lf_rml"
ALLOWED = (
    "_quartr2_lf_rml_train",
    "data.train_data",
    "data.mix",
    "data.train_batch_size",
    "data.gen_batch_size",
    "reward_map.quartr_b2_2nd33_lf_rml",
    "asr.expected_training_rows",
    "asr.expected_training_steps",
    "asr.segment_cf.apply_to_single_segment",
    "trainer.total_training_steps",
    "trainer.val_at_end",
    "trainer.experiment_name",
    "trainer.default_hdfs_dir",
    "trainer.default_local_dir",
    "trainer.validation_data_dir",
    "asr.validation_remote_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
)


def differences(before, after, prefix=""):
    if isinstance(before, dict) and isinstance(after, dict):
        output = []
        for key in sorted(before.keys() | after.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in before or key not in after:
                output.append(
                    {
                        "key": path,
                        "before": before.get(key),
                        "after": after.get(key),
                        "before_present": key in before,
                        "after_present": key in after,
                    }
                )
            else:
                output.extend(differences(before[key], after[key], path))
        return output
    if before == after:
        return []
    return [{"key": prefix, "before": before, "after": after, "before_present": True, "after_present": True}]


def allowed(key):
    return any(key == root or key.startswith(root + ".") for root in ALLOWED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=[48, 128], default=48)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    baseline_bytes = args.baseline.read_bytes()
    assert hashlib.sha256(baseline_bytes).hexdigest() == (
        "a4025bb34b8d5ba0f556909bbe8c073da1d2a1c3cd91a245d7186e6199eb22f5"
    ), "必须使用已审计 d8ktlsry baseline"
    previous = json.loads(baseline_bytes)["config"]
    args.output.mkdir(parents=True, exist_ok=True)
    original_home = os.environ.get("HOME")
    os.environ["HOME"] = "/root"
    OmegaConf.register_new_resolver("eval", lambda expression: eval(expression, {"__builtins__": {}}, {}), replace=True)
    common = [f"hydra.searchpath=[file://{root}/verl/trainer/config]", f"data.train_batch_size={args.batch_size}"]
    try:
        with initialize_config_dir(config_dir=str(root / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
            raw = OmegaConf.to_container(compose(config_name=CONFIG, overrides=common), resolve=True)
            restoration = []
            for item in differences(previous, raw):
                key = item["key"]
                if allowed(key):
                    continue
                if not item["before_present"]:
                    if item["after"] is None:
                        restoration.append(key + "=[]")
                    restoration.append("~" + key)
                else:
                    restoration.append(("" if item["after_present"] else "+") + key + "=" + json.dumps(item["before"]))
            overrides = common + restoration
            candidate = OmegaConf.to_container(compose(config_name=CONFIG, overrides=overrides), resolve=True)
            dry_overrides = overrides + [
                "trainer.logger=[console]",
                "trainer.total_training_steps=2",
                "asr.expected_training_steps=2",
                "trainer.test_freq=-1",
                "trainer.save_freq=-1",
                "trainer.val_at_end=false",
                "trainer.experiment_name=remax_b2_2nd33_lf_rml_dryrun_20261219",
            ]
            dry = OmegaConf.to_container(compose(config_name=CONFIG, overrides=dry_overrides), resolve=True)
    finally:
        if original_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = original_home
    effective = differences(previous, candidate)
    assert all(allowed(item["key"]) for item in effective), effective
    assert candidate["actor_rollout_ref"]["actor"]["optim"] == previous["actor_rollout_ref"]["actor"]["optim"]
    assert candidate["rewards"] == previous["rewards"]
    assert candidate["data"]["val_data"] == previous["data"]["val_data"]
    assert candidate["actor_rollout_ref"]["rollout"]["n"] == 8
    assert candidate["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 128
    assert candidate["actor_rollout_ref"]["actor"]["ppo_epochs"] == 1
    assert candidate["trainer"]["total_epochs"] == previous["trainer"]["total_epochs"] == 8
    assert candidate["trainer"]["n_gpus_per_node"] == 8 and candidate["trainer"]["nnodes"] == 1
    assert (
        candidate["trainer"]["val_at_end"]
        and candidate["trainer"]["save_freq"] == candidate["trainer"]["test_freq"] == 100
    )
    relative = "plugins/phimm/src/recipe/phimm/utils/tn.py"
    hashes = {}
    for revision in ("fdb17836a", "9175ba257", "HEAD"):
        source = subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{relative}"])
        hashes[revision] = hashlib.sha256(source).hexdigest()
    assert set(hashes.values()) == {"07f923d09053569066cf74b4c99ea08bcd2fdd0bb322af18b4f8a33f5bd7dfe6"}
    split_path = "plugins/phimm/src/recipe/phimm/data/dataset.py"
    pinned = subprocess.check_output(["git", "-C", str(root), "show", f"152a26f3c:{split_path}"]).decode()
    split_asts = []
    for source in (pinned, (root / split_path).read_text()):
        function = next(
            node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "random_split"
        )
        split_asts.append(ast.dump(function, include_attributes=False))
    assert split_asts[0] == split_asts[1]
    pinned_audio = subprocess.check_output(["git", "-C", str(root), "show", "152a26f3c:verl/audio_source.py"])
    assert pinned_audio == (root / "verl/audio_source.py").read_bytes()
    result = {
        "timestamp": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "base_commit": "b863ebc9bf2b4c4100b6a4f32d5dcef4affcb924",
        "baseline_code_commit": "9175ba257d2e9f52730ccfcc5e94a873505af94e",
        "normalizer_sha256": hashes,
        "random_split_ast_matches_rs6": True,
        "audio_source_matches_rs6": True,
        "batch_size": args.batch_size,
        "restoration_count": len(restoration),
        "effective_diff_count": len(effective),
        "launch_authorized": False,
        "dry_run_executed": False,
        "pool": None,
    }
    for name, value in {
        "config-raw-diff": differences(previous, raw),
        "config-diff": effective,
        "config-resolved": candidate,
        "restoration-overrides": restoration,
        "launch-overrides": overrides,
        "dryrun-overrides": dry_overrides,
        "dryrun-resolved": dry,
        "dryrun-vs-production-diff": differences(candidate, dry),
        "preflight-summary": result,
    }.items():
        (args.output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
