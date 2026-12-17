"""研究线：仅在CPU核验训练manifest、验证清单和Hydra配置，不申请GPU。"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "plugins/phimm/src/recipe/phimm/config"
CONFIG_NAME = "v2611_dev/earnings/prompt_ctx/remax_2611s3a_lsurgent_rl100_20261217"
ORIGINAL_TRAIN_PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/train_100step"
ORIGINAL_MANIFEST = "e3f1485716a2429bbea5e6c1f4fe40938cc3048ffa442c8c09f18f42ce4a9797"
TRAIN_PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/train_100step_lowercase_ref_v1"
EXPECTED_MANIFEST = "031ac6a7b8e16a59010ae74106a24c30087b856726b9e4660b14245bad797092"
BASE = "fb13aa6fa92444c60124512cff78e1e43920d466"
ORIGINAL_RUN = "40017e21a8946c5d3f2ee4ebfdbce57953a28ae8"
SEED = "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/"


def now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def configuration(name=CONFIG_NAME):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name=name,
            overrides=["hydra.searchpath=[file://" + str(ROOT / "verl/trainer/config") + "]"],
        )


def entries(value):
    for item in value:
        if OmegaConf.is_list(item) or isinstance(item, list):
            yield from entries(item)
        else:
            yield item


def verify_configuration(config):
    train = list(entries(config.data.train_data))
    validation = list(entries(config.data.val_data))
    assert len(train) == 1
    assert train[0].jsonl_paths == TRAIN_PREFIX + "/data.jsonl"
    assert config.asr.training_manifest_sha256 == EXPECTED_MANIFEST
    assert train[0].post_process.add_field.fields.data_source == "ls_urgent_train"
    assert len(config.data.mix) == 1 and len(config.data.mix[0].datasource) == 1
    assert config.data.mix[0].datasource[0].name == "ls_urgent_train"
    assert config.data.mix[0].datasource[0].sample == 12800
    assert config.data.train_batch_size == 128
    assert config.actor_rollout_ref.model.path == SEED
    assert config.trainer.nnodes == 1 and config.trainer.n_gpus_per_node == 8
    assert config.trainer.total_training_steps == config.asr.expected_training_steps == 100
    assert config.asr.expected_training_rows == 12800
    assert config.trainer.val_before_train
    assert config.trainer.test_freq == config.trainer.save_freq == 50
    assert config.trainer.resume_mode == "disable" and config.trainer.resume_from_path is None
    sources = [entry.post_process.add_field.fields.data_source for entry in validation]
    assert set(sources) == {
        "ls_test_clean_original",
        "ls_test_clean_seed0",
        "ls_test_other_original",
        "ls_test_other_seed0",
        "urgent2024",
        "urgent2024_clean",
        "earnings21",
        "earnings22",
        "coraal",
    }
    assert len(sources) == 9
    for entry in validation:
        assert str(entry.jsonl_paths).startswith("az://")
        assert "seed1" not in str(entry.jsonl_paths)
        assert config.reward_map[entry.post_process.add_field.fields.data_source] in config.rewards
    baseline = configuration("v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs")
    for key in ("rewards", "algorithm"):
        assert OmegaConf.to_container(config[key], resolve=True) == OmegaConf.to_container(baseline[key], resolve=True)
    actor = OmegaConf.to_container(config.actor_rollout_ref, resolve=True)
    original_actor = OmegaConf.to_container(baseline.actor_rollout_ref, resolve=True)
    actor["model"].pop("path")
    original_actor["model"].pop("path")
    for section, key in (("trace", "experiment_name"), ("prometheus", "served_model_name")):
        actor["rollout"][section].pop(key)
        original_actor["rollout"][section].pop(key)
    assert actor == original_actor
    assert config.trainer.experiment_name != baseline.trainer.experiment_name
    assert config.trainer.default_hdfs_dir != baseline.trainer.default_hdfs_dir
    return train, validation


def fetch_manifest(uri, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bf.copy(uri, str(path), overwrite=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows
    return rows, {"uri": uri, "count": len(rows), "sha256": digest(path)}


def verify_lowercase_derivation(rows, original_rows):
    assert len(rows) == len(original_rows)
    allowed = {"text", "prompt", "gt_output", "data_source"}
    for row, original in zip(rows, original_rows, strict=True):
        assert {key: value for key, value in row.items() if key not in allowed} == {
            key: value for key, value in original.items() if key not in allowed
        }
        assert row["text"] == original["text"].lower()
        assert (
            row["prompt"]
            == "<|user|><|audio_1|>Detect the language and transcribe the audio clip into text.<|end|><|assistant|>"
        )
        assert row["gt_output"] == "Audio Language: English.\n<ASR><lang=English><TXT>" + row["text"] + "</TXT></ASR>"
        assert row["data_source"] == "asr"


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    config = configuration()
    train, validation = verify_configuration(config)
    (output / "effective_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    train_rows, train_receipt = fetch_manifest(train[0].jsonl_paths, output / "manifests/train.jsonl")
    assert train_receipt["sha256"] == EXPECTED_MANIFEST
    assert len(train_rows) == len({row["id"] for row in train_rows}) == 12800
    assert all(str(row["audio_path"]).startswith(ORIGINAL_TRAIN_PREFIX + "/audio.zip!") for row in train_rows)
    original_rows, original_receipt = fetch_manifest(
        ORIGINAL_TRAIN_PREFIX + "/data.jsonl", output / "manifests/train_original.jsonl"
    )
    assert original_receipt["sha256"] == ORIGINAL_MANIFEST
    verify_lowercase_derivation(train_rows, original_rows)
    train_receipt["derived_from"] = original_receipt
    train_receipt["audio_and_other_fields_preserved"] = True
    bf.copy(ORIGINAL_TRAIN_PREFIX + "/summary.json", str(output / "training_summary.json"), overwrite=True)
    summary = json.loads((output / "training_summary.json").read_text())
    assert summary["manifest_sha256"] == ORIGINAL_MANIFEST
    assert summary["zip_index_verified_count"] == summary["readback_count"] == 12800
    assert summary["saved_reference_count"] == 0
    receipts, groups = {}, {}
    for entry in validation:
        source = entry.post_process.add_field.fields.data_source
        paths = sorted(bf.glob(entry.jsonl_paths)) if "*" in entry.jsonl_paths else [entry.jsonl_paths]
        assert paths, source
        groups[source] = []
        receipts[source] = []
        if source in {"earnings21", "earnings22", "coraal"}:
            for uri in paths:
                receipts[source].append({"uri": uri, "content_verified": False})
            rows, sampled = fetch_manifest(paths[0], output / "manifests" / (source + "_sample.jsonl"))
            receipts[source][0].update(sampled, content_verified=True)
            groups[source].extend(rows)
            continue
        for index, uri in enumerate(paths):
            rows, receipt = fetch_manifest(uri, output / "manifests" / (source + "_" + str(index) + ".jsonl"))
            receipts[source].append(receipt)
            groups[source].extend(rows)
    for split, expected in (("clean", 2620), ("other", 2939)):
        original = groups["ls_test_" + split + "_original"]
        noisy = groups["ls_test_" + split + "_seed0"]
        assert len(original) == len(noisy) == expected
        original_refs = {str(row["id"]): row["text"] for row in original}
        noisy_refs = {str(row["id"]): row["text"] for row in noisy}
        assert len(original_refs) == len(noisy_refs) == expected
        assert original_refs == noisy_refs
        assert not set(original_refs).intersection(str(row["id"]) for row in train_rows)
    assert len(groups["urgent2024"]) == len(groups["urgent2024_clean"]) == 1000
    assert {row["id"]: row["text"] for row in groups["urgent2024"]} == {
        row["id"]: row["text"] for row in groups["urgent2024_clean"]
    }
    tracked = [
        "plugins/phimm/src/recipe/phimm/utils/tn.py",
        "plugins/phimm/src/recipe/phimm/reward",
        "plugins/phimm/src/recipe/phimm/utils/open_asr_normalizer",
        "plugins/phimm/src/recipe/phimm/agentic/scoring.py",
    ]
    diff = subprocess.check_output(["git", "diff", ORIGINAL_RUN, "HEAD", "--", *tracked], text=True, cwd=ROOT)
    (output / "original_run_reward_tn_normalizer.diff").write_text(diff)
    code_hashes = {}
    for relative in (
        "plugins/phimm/src/recipe/phimm/reward/asr_vote.py",
        "plugins/phimm/src/recipe/phimm/reward/asr_measure.py",
        "plugins/phimm/src/recipe/phimm/reward/asr_metrics.py",
        "plugins/phimm/src/recipe/phimm/reward/asr_eval.py",
        "plugins/phimm/src/recipe/phimm/utils/tn.py",
        "plugins/phimm/src/recipe/phimm/agentic/scoring.py",
    ):
        original = subprocess.check_output(["git", "show", ORIGINAL_RUN + ":" + relative], cwd=ROOT)
        code_hashes[relative] = {
            "original_run_sha256": hashlib.sha256(original).hexdigest(),
            "current_sha256": digest(ROOT / relative),
        }
    write_json(output / "code_hashes.json", code_hashes)
    tn = ROOT / tracked[0]
    receipt = {
        "line": "研究线",
        "observed_pst": now(),
        "base_commit": BASE,
        "original_run_commit": ORIGINAL_RUN,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "tn_path": tracked[0],
        "tn_sha256": digest(tn),
        "requested_tn_path_exists": (ROOT / "verl/utils/tn.py").exists(),
        "train": train_receipt,
        "validation": receipts,
        "validation_counts": {
            key: len(rows) if key not in {"earnings21", "earnings22", "coraal"} else None
            for key, rows in groups.items()
        },
        "openlong_manifest_counts": {key: len(receipts[key]) for key in ("earnings21", "earnings22", "coraal")},
        "openlong_verification_scope": (
            "沿用原配方全部URI并枚举展开清单；每个语料完整读取首份manifest；"
            "其余未逐份下载核SHA256，不声称完成全量dataset loader dry-run"
        ),
        "gpu_hours": 0,
        "training_submitted": False,
    }
    write_json(output / "cpu_preflight.json", receipt)
    print(
        json.dumps({key: value for key, value in receipt.items() if key != "validation"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
