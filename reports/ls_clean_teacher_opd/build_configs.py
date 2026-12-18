"""Build the D1/D2/S training and diagnostic configs from control A's resolved config.

Control A is ``remax_2611s3a_lsurgent_rl1367_20261217`` (resumed from the rl100
run at @100 and stopped at @400). ``a_resume1367.yaml`` is its exact resolved
config. Every new group starts from the seed (no resume), reuses A's manifest,
mix groups/seeds and validation sets, and changes only the keys listed in
``COMMON`` (run plumbing) plus the keys of its own group. ``build`` asserts that.

Usage::

    python reports/ls_clean_teacher_opd/build_configs.py --output /tmp/ls-opd --d2-coef 0.123
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
A_CONFIG = HERE / "a_resume1367.yaml"
A_CONFIG_SHA256 = "87cf13a5816255e9ec397a5d075d6bc518b5f1ab91411436367934c10a5c4522"
A_RUN = "remax_2611s3a_lsurgent_rl1367_20261217"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/outputs/v2611/"
LOCAL_ROOT = "/home/boren/checkpoints/v2611/"
TRAINER = "recipe.phimm.agentic.clean_teacher_trainer.CleanTeacherTrainerSync"
STEPS = 400
RUNS = {
    "diag": "remax_2611s3a_lsopd_diag_20261217",
    "d1": "remax_2611s3a_lsopd_d1_20261217",
    "d2": "remax_2611s3a_lsopd_d2_20261217",
    "s": "remax_2611s3a_lsopd_s_20261217",
    "c": "remax_2611s3a_lsopd_c_20261217",
    "smoke": "remax_2611s3a_lsopd_smoke3_20261217",
    "se": "remax_2611s3a_lsopd_se_20261217",
    "se_smoke": "remax_2611s3a_lsopd_se_smoke_20261217",
    "se2": "remax_2611s3a_lsopd_se2_20261217",
    "l": "remax_2611s3a_lsopd_l_20261218",
    "f1": "remax_2611s3a_lsopd_f1_20261218",
    "f2": "remax_2611s3a_lsopd_f2_20261218",
    "f1_calib": "remax_2611s3a_lsopd_f1calib_20261218",
}
# S-E: S plus a trainable audio encoder + projector. The seed's SFT stage froze the encoder
# (config.json embd_layer.freeze_audio_processor = true), so there is no seed encoder lr to reuse;
# the task's fallback is 0.1x the LoRA lr. Validation sees the encoder via a base-weight resync.
SE_PATTERN = r"embed_tokens_extend\.(encoder|audio_projection)\."
SE_LR_RATIO = 0.1
# S-E2 (Researcher, 12-17): same as S-E but encoder/projector at the LoRA lr; validated at @200 too
# (stop-loss check), so test_freq and the base resync move to 200.
SE2_LR_RATIO = 1.0
SE2_TEST_FREQ = 200
# Round 2 (Researcher 12-18, baseline S-E2@400); each group differs from S-E2 in one factor only.
# L: continue the S-E2 run from its @400 checkpoint (model, optimizer, dataloader) to one full pass.
L_STEPS = 1367
# F2: encoder/projector at 2x the LoRA lr (4.8e-6); the LoRA lr is unchanged.
F2_LR_RATIO = 2.0
# F1: encoder feature-consistency loss, coef * (1 - cos) between the trained encoder on the noisy audio
# and the frozen seed encoder on the paired clean recording (frame-wise, per-utterance mean). The coef
# is fixed before training from a coef-0 calibration run (F1_CALIB_STEPS steps logging both losses):
# coef = mean CE / mean feature loss, so both terms start at the same magnitude.
F1_CALIB_STEPS = 3
# Calibration run remax_2611s3a_lsopd_f1calib_20261218 (commit bf65fc3c3, 12-18 06:02 PST), steps 1-3:
# CE 0.4049 / 0.4478 / 0.3566, feature loss 0.01190 / 0.01273 / 0.01368 -> 0.4031 / 0.01277 = 31.56.
F1_COEF = 31.6
FEATURE_CONSISTENCY = {
    "module": "embed_tokens_extend.encoder",
    "builder": "hf_qwen35_audio.frozen_encoder:frozen_audio_encoder",
    "inputs": ["clean_input_audio_embeds", "clean_audio_attention_mask"],
}
F1_FEATURE_KEYS = {
    f"actor_rollout_ref.actor.fsdp_config.feature_consistency.{key}" for key in ("coef", *FEATURE_CONSISTENCY)
}
# Keys each round-2 group may change relative to S-E2 (besides run naming).
ROUND2_RUN_KEYS = {
    "trainer.experiment_name",
    "trainer.default_hdfs_dir",
    "trainer.default_local_dir",
    "trainer.validation_data_dir",
    "asr.validation_remote_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
}
ROUND2_KEYS = {
    "l": {
        "trainer.resume_mode",
        "trainer.resume_from_path",
        "trainer.total_training_steps",
        "asr.expected_training_steps",
    },
    "f2": {"actor_rollout_ref.actor.optim.override_optimizer_config.param_groups"},
    # The clean path rides along in extra_info, as for D1/D2.
    "f1": {"data.train_data", *F1_FEATURE_KEYS},
}
# C (cheat): RL on the simulated LS test seed0 noise realisation itself, 200 steps (~4.6 passes).
C_MANIFEST = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/c_cheat_test_seed0_v1/data.jsonl"
C_MANIFEST_SHA256 = "9dc332c97257ed0f96646d183b79cc04187f6bde229f7570d9de8103e035f80d"
C_ROWS = 5559
C_STEPS = 200
SEED1 = {
    "ls_test_clean_seed0": (
        "ls_test_clean_seed1",
        "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/renders/test-clean_seed1/data_zip.jsonl",
    ),
    "ls_test_other_seed0": (
        "ls_test_other_seed1",
        "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/renders/test-other_seed1/data_zip.jsonl",
    ),
}
# Run plumbing shared by every training group (start from the seed, stop at A's last full validation).
COMMON = {
    "trainer.experiment_name",
    "trainer.default_hdfs_dir",
    "trainer.default_local_dir",
    "trainer.validation_data_dir",
    "asr.validation_remote_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
    "trainer.resume_mode",
    "trainer.resume_from_path",
    "trainer.total_training_steps",
    "asr.expected_training_steps",
    "trainer.test_freq",
    "trainer.v1.trainer_class",
}
GROUP_KEYS = {
    "d1": {"asr.clean_teacher", "data.train_data"},
    "d2": {"asr.clean_teacher", "data.train_data"},
    "s": {
        "asr.clean_teacher",
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.actor.use_kl_loss",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.calculate_log_probs",
    },
    "se": {
        "asr.clean_teacher",
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.actor.use_kl_loss",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.calculate_log_probs",
        # null in A, so the flattened diff shows the null key removed and the nested key added.
        "actor_rollout_ref.actor.optim.override_optimizer_config",
        "actor_rollout_ref.actor.optim.override_optimizer_config.param_groups",
        "actor_rollout_ref.rollout.custom.lora_base_resync_freq",
    },
    "se2": {
        "asr.clean_teacher",
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.actor.use_kl_loss",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.calculate_log_probs",
        "actor_rollout_ref.actor.optim.override_optimizer_config",
        "actor_rollout_ref.actor.optim.override_optimizer_config.param_groups",
        "actor_rollout_ref.rollout.custom.lora_base_resync_freq",
    },
    # Data only: manifest, its mix/size bookkeeping, epochs to reach 200 steps, and the extra
    # seed1 validation sets (+ their scorer mapping) requested for C. test_freq is in COMMON.
    "c": {
        "data.train_data",
        "data.mix",
        "trainer.total_epochs",
        "asr.expected_training_rows",
        "asr.training_manifest_sha256",
        "data.val_data",
        "reward_map.ls_test_clean_seed1",
        "reward_map.ls_test_other_seed1",
    },
}
LS_NOISY = ("ls_test_clean_seed0", "ls_test_other_seed0")


def flatten(value, prefix=""):
    if isinstance(value, dict) and value:
        out = {}
        for name, child in value.items():
            key = f"{prefix}.{name}" if prefix else name
            # Treat these subtrees as single values so diffs stay readable.
            if key in ("asr.clean_teacher", "data.train_data", "data.val_data", "data.mix"):
                out[key] = child
            else:
                out.update(flatten(child, key))
        return out
    return {prefix: value}


def load_a():
    assert hashlib.sha256(A_CONFIG.read_bytes()).hexdigest() == A_CONFIG_SHA256, "A config changed"
    config = OmegaConf.load(A_CONFIG)
    assert config.trainer.experiment_name == A_RUN
    return config


def set_run(config, run):
    config.trainer.experiment_name = run
    config.trainer.default_hdfs_dir = OUTPUT_ROOT + run
    config.trainer.default_local_dir = LOCAL_ROOT + run
    config.trainer.validation_data_dir = LOCAL_ROOT + run + "/val_data_gen"
    config.asr.validation_remote_dir = OUTPUT_ROOT + run + "/val_data_gen"
    config.actor_rollout_ref.rollout.trace.experiment_name = run


def add_seed1_validation(config):
    """Insert the seed1 noise realisation of each LS noisy test set right after its seed0 entry."""
    groups = []
    for group in OmegaConf.to_container(config.data.val_data):
        entries = []
        for entry in group:
            entries.append(entry)
            source = entry["post_process"]["add_field"]["fields"]["data_source"]
            if source in SEED1:
                name, path = SEED1[source]
                twin = copy.deepcopy(entry)
                twin["jsonl_paths"] = path
                twin["post_process"]["add_field"]["fields"]["data_source"] = name
                entries.append(twin)
                config.reward_map[name] = config.reward_map[source]
        groups.append(entries)
    config.data.val_data = groups


def training_config(group, d2_coef=None):
    config = load_a()
    set_run(config, RUNS[group])
    config.trainer.resume_mode = "disable"
    config.trainer.resume_from_path = None
    config.trainer.total_training_steps = STEPS
    config.asr.expected_training_steps = STEPS
    # A validated at @200 and @400; the new groups only need the aligned @400 point.
    config.trainer.test_freq = STEPS
    config.trainer.v1.trainer_class = TRAINER
    if group == "c":
        config.trainer.total_training_steps = C_STEPS
        config.asr.expected_training_steps = C_STEPS
        config.trainer.test_freq = 100
        config.data.train_data[0].jsonl_paths = C_MANIFEST
        config.data.mix = [
            {
                "shuffle": True,
                "datasource": [{"name": "ls_urgent_train", "sample": C_ROWS, "shuffle": True, "shuffle_seed": 42}],
            }
        ]
        # 43 full batches per pass; 200 steps need 5 passes (the loader order repeats each pass).
        config.trainer.total_epochs = 5
        config.asr.expected_training_rows = C_ROWS
        config.asr.training_manifest_sha256 = C_MANIFEST_SHA256
        add_seed1_validation(config)
        return config
    if group in ("d1", "d2"):
        if group == "d2" and (d2_coef is None or not d2_coef > 0):
            raise ValueError("D2 needs the pre-registered positive distillation coefficient")
        config.asr.clean_teacher = {
            "mode": "distill",
            "clean_audio_key": "original_audio_path",
            "wer_weight": 0.0 if group == "d1" else 1.0,
            "distill_coef": 1.0 if group == "d1" else float(d2_coef),
            "student_logprob": "rollout",
        }
        extra = list(config.data.train_data[0].post_process.verl_format.extra_keys)
        config.data.train_data[0].post_process.verl_format.extra_keys = [*extra, "original_audio_path"]
    elif group in ("s", "se", "se2"):
        config.asr.clean_teacher = {"mode": "sft"}
        config.actor_rollout_ref.actor.policy_loss.loss_mode = "gpg"
        config.actor_rollout_ref.actor.use_kl_loss = False
        config.actor_rollout_ref.rollout.n = 1
        config.actor_rollout_ref.rollout.calculate_log_probs = False
        if group in ("se", "se2"):
            assert config.actor_rollout_ref.actor.optim.override_optimizer_config is None
            if group == "se2":
                config.trainer.test_freq = SE2_TEST_FREQ
            lr = config.actor_rollout_ref.actor.optim.lr * (SE_LR_RATIO if group == "se" else SE2_LR_RATIO)
            config.actor_rollout_ref.actor.optim.override_optimizer_config = {
                "param_groups": [{"pattern": SE_PATTERN, "lr": lr}]
            }
            config.actor_rollout_ref.rollout.custom.lora_base_resync_freq = config.trainer.test_freq
    else:
        raise ValueError(group)
    return config


def round2_config(group, f1_coef=None):
    """Round-2 groups are S-E2 plus exactly one change (see ROUND2_KEYS)."""
    config = training_config("se2")
    set_run(config, RUNS[group])
    if group == "f1":
        if f1_coef is None or not f1_coef >= 0:
            raise ValueError("F1 needs the pre-registered feature-consistency coefficient")
        config.actor_rollout_ref.actor.fsdp_config.feature_consistency = {"coef": float(f1_coef), **FEATURE_CONSISTENCY}
        extra = list(config.data.train_data[0].post_process.verl_format.extra_keys)
        config.data.train_data[0].post_process.verl_format.extra_keys = [*extra, "original_audio_path"]
        return config
    if group == "l":
        config.trainer.resume_mode = "resume_path"
        config.trainer.resume_from_path = LOCAL_ROOT + RUNS["se2"] + f"/global_step_{STEPS}"
        config.trainer.total_training_steps = L_STEPS
        config.asr.expected_training_steps = L_STEPS
    elif group == "f2":
        lr = config.actor_rollout_ref.actor.optim.lr * F2_LR_RATIO
        config.actor_rollout_ref.actor.optim.override_optimizer_config.param_groups = [
            {"pattern": SE_PATTERN, "lr": lr}
        ]
    else:
        raise ValueError(group)
    return config


def check_round2(group, changes):
    unexpected = set(changes) - ROUND2_RUN_KEYS - ROUND2_KEYS[group]
    assert not unexpected, f"{group}: unexpected changes vs S-E2 {sorted(unexpected)}"
    missing = ROUND2_KEYS[group] - set(changes)
    assert not missing, f"{group}: intended changes vs S-E2 missing {sorted(missing)}"
    if group == "f1":
        before = copy.deepcopy(changes["data.train_data"]["a"])
        after = copy.deepcopy(changes["data.train_data"]["new"])
        after[0]["post_process"]["verl_format"]["extra_keys"].remove("original_audio_path")
        assert before == after, "F1 may only add the clean path to the formatted extra_info"


def f1_calibration_config():
    """F1 with coef 0 for a few steps: logs the CE and the feature loss at the seed, trains like S-E2."""
    config = round2_config("f1", 0.0)
    set_run(config, RUNS["f1_calib"])
    config.trainer.total_training_steps = F1_CALIB_STEPS
    config.asr.expected_training_steps = F1_CALIB_STEPS
    config.trainer.save_freq = -1
    config.trainer.test_freq = -1
    config.actor_rollout_ref.rollout.custom.lora_base_resync_freq = -1
    return config


def diagnostic_config(oracle_samples=16):
    config = load_a()
    set_run(config, RUNS["diag"])
    config.trainer.resume_mode = "disable"
    config.trainer.resume_from_path = None
    config.trainer.val_only = True
    config.trainer.val_before_train = True
    config.trainer.v1.trainer_class = TRAINER
    groups = []
    for group in config.data.val_data:
        kept = [entry for entry in group if entry.post_process.add_field.fields.data_source in LS_NOISY]
        if kept:
            groups.append(kept)
    assert [entry.post_process.add_field.fields.data_source for group in groups for entry in group] == list(LS_NOISY)
    config.data.val_data = groups
    config.asr.oracle_samples = oracle_samples
    return config


def smoke_config():
    """1 D1 step for the tokenization fix, preceded by seed@0 greedy decoding of LS noisy seed0+seed1."""
    config = training_config("d1")
    set_run(config, RUNS["smoke"])
    config.trainer.total_training_steps = 1
    config.asr.expected_training_steps = 1
    config.trainer.save_freq = -1
    config.trainer.test_freq = -1
    config.trainer.val_before_train = True
    add_seed1_validation(config)
    keep = set(LS_NOISY) | {name for name, _ in SEED1.values()}
    groups = []
    for group in config.data.val_data:
        kept = [entry for entry in group if entry.post_process.add_field.fields.data_source in keep]
        if kept:
            groups.append(kept)
    config.data.val_data = groups
    return config


def se_smoke_config():
    """2 S-E steps validated after each step (base resync each step) on LS test-clean seed0 only."""
    config = training_config("se")
    set_run(config, RUNS["se_smoke"])
    config.trainer.total_training_steps = 2
    config.asr.expected_training_steps = 2
    config.trainer.save_freq = -1
    config.trainer.test_freq = 1
    config.actor_rollout_ref.rollout.custom.lora_base_resync_freq = 1
    config.trainer.val_before_train = True
    groups = []
    for group in config.data.val_data:
        kept = [entry for entry in group if entry.post_process.add_field.fields.data_source == "ls_test_clean_seed0"]
        if kept:
            groups.append(kept)
    config.data.val_data = groups
    return config


def diff(before, after):
    old = flatten(OmegaConf.to_container(before, resolve=True))
    new = flatten(OmegaConf.to_container(after, resolve=True))
    return {
        key: {"a": old.get(key, "<absent>"), "new": new.get(key, "<absent>")}
        for key in sorted(set(old) | set(new))
        if old.get(key, "<absent>") != new.get(key, "<absent>")
    }


def check(group, changes):
    allowed = COMMON | GROUP_KEYS[group]
    unexpected = set(changes) - allowed
    assert not unexpected, f"{group}: unexpected changes {sorted(unexpected)}"
    if group in ("d1", "d2"):
        a_data = copy.deepcopy(changes["data.train_data"]["a"])
        new_data = copy.deepcopy(changes["data.train_data"]["new"])
        new_data[0]["post_process"]["verl_format"]["extra_keys"].remove("original_audio_path")
        assert a_data == new_data, "D groups may only add the clean path to the formatted extra_info"


def build(output, d2_coef=None, f1_coef=None):
    output.mkdir(parents=True, exist_ok=True)
    a = load_a()
    receipts = {}
    groups = ["d1", "s", "c", "se", "se2"] + (["d2"] if d2_coef is not None else [])
    for group in groups:
        config = training_config(group, d2_coef)
        changes = diff(a, config)
        check(group, changes)
        path = output / f"{group}.yaml"
        OmegaConf.save(config, path, resolve=True)
        (output / f"{group}_vs_a.json").write_text(json.dumps(changes, ensure_ascii=False, indent=2) + "\n")
        receipts[group] = {
            "config": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "changed_keys": sorted(changes),
        }
    se2 = training_config("se2")
    for group in [name for name in ROUND2_KEYS if name != "f1" or f1_coef is not None]:
        config = round2_config(group, f1_coef)
        changes = diff(se2, config)
        check_round2(group, changes)
        path = output / f"{group}.yaml"
        OmegaConf.save(config, path, resolve=True)
        (output / f"{group}_vs_se2.json").write_text(json.dumps(changes, ensure_ascii=False, indent=2) + "\n")
        receipts[group] = {
            "config": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "changed_keys_vs_se2": sorted(changes),
        }
    OmegaConf.save(f1_calibration_config(), output / "f1_calib.yaml", resolve=True)
    OmegaConf.save(smoke_config(), output / "smoke3.yaml", resolve=True)
    OmegaConf.save(se_smoke_config(), output / "se_smoke.yaml", resolve=True)
    config = diagnostic_config()
    path = output / "diag.yaml"
    OmegaConf.save(config, path, resolve=True)
    receipts["diag"] = {"config": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (output / "configs.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2) + "\n")
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d2-coef", type=float, default=None)
    parser.add_argument("--f1-coef", type=float, default=None)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.output, arguments.d2_coef, arguments.f1_coef), ensure_ascii=False, indent=2))
