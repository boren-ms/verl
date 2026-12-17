"""研究线CPU配置回归。"""

import pytest

from reports.ls_urgent_rl100.analyze import gain, render
from reports.ls_urgent_rl100.prepare import (
    EXPECTED_MANIFEST,
    configuration,
    entries,
    verify_configuration,
    verify_lowercase_derivation,
)
from reports.ls_urgent_rl100.seed_gate import SEED_CLEAN, verify_seed
from reports.ls_urgent_rl100.submit import TRAIN_MANIFEST_SHA256, check_approval, check_manifest


def test_training_and_validation_recipe():
    train, validation = verify_configuration(configuration())
    assert len(train) == 1
    assert len(validation) == 9
    assert configuration().asr.training_manifest_sha256 == EXPECTED_MANIFEST == TRAIN_MANIFEST_SHA256


def test_manifest_config_sha_is_pinned():
    config = configuration()
    config.asr.training_manifest_sha256 = "e3f1485716a2429bbea5e6c1f4fe40938cc3048ffa442c8c09f18f42ce4a9797"
    with pytest.raises(AssertionError):
        verify_configuration(config)
    with pytest.raises(ValueError, match="必须一致"):
        check_manifest(b"{}\n", config)


def test_corrupt_manifest_is_rejected():
    with pytest.raises(ValueError, match="SHA256或条数"):
        check_manifest(b"{}\n", configuration())


def test_lowercase_derivation_preserves_audio_and_other_fields():
    original = {"id": "example", "text": "THE QUICK FOX", "audio_path": "archive.zip!1:2", "sim_seed": 0}
    derived = {
        **original,
        "text": "the quick fox",
        "data_source": "asr",
        "prompt": "<|user|><|audio_1|>Detect the language and transcribe the audio clip into text.<|end|><|assistant|>",
        "gt_output": "Audio Language: English.\n<ASR><lang=English><TXT>the quick fox</TXT></ASR>",
    }
    verify_lowercase_derivation([derived], [original])
    with pytest.raises(AssertionError):
        verify_lowercase_derivation([{**derived, "audio_path": "changed.zip!1:2"}], [original])
    with pytest.raises(AssertionError):
        verify_lowercase_derivation([{**derived, "text": "THE QUICK FOX"}], [original])


def test_seed_gate_accepts_aligned_scores():
    metrics = {"val-core/" + source + "/p_err/mean@1": value for source, value in SEED_CLEAN.items()}
    assert len(verify_seed(metrics, 0.005)) == 2


def test_seed_gate_rejects_misaligned_scores():
    metrics = {"val-core/" + source + "/p_err/mean@1": value * 1.01 for source, value in SEED_CLEAN.items()}
    with pytest.raises(ValueError, match="禁止训练"):
        verify_seed(metrics, 0.005)


def test_unassigned_pool_is_rejected():
    with pytest.raises(ValueError):
        check_approval({"experiment_checks_approved": True, "canonical_tn_path_approved": True})


def test_nine_validation_sources_use_real_scorer():
    from recipe.phimm.agentic.scoring import score_response

    config = configuration()
    for entry in entries(config.data.val_data):
        source = entry.post_process.add_field.fields.data_source
        result = score_response(
            config,
            {"data_source": source, "reward_model": {"ground_truth": "THE QUICK BROWN FOX"}},
            "THE QUICK BROWN FOX",
        )
        assert (result["n_err"], result["n_ref"]) == (0, 4), source


def test_gain_sign_and_missing_checkpoints():
    assert gain(0.1, 0.08) == pytest.approx(0.2)
    assert gain(0.1, 0.2) == -1
    with pytest.raises(ValueError):
        gain(0, 0.1)
    with pytest.raises(ValueError):
        render({0: {}})
