"""研究线CPU配置回归。"""

from reports.ls_urgent_rl100.prepare import configuration, entries, verify_configuration
from reports.ls_urgent_rl100.seed_gate import SEED_CLEAN, verify_seed
from reports.ls_urgent_rl100.submit import check_approval
from reports.ls_urgent_rl100.analyze import gain, render

import pytest


def test_training_and_validation_recipe():
    train, validation = verify_configuration(configuration())
    assert len(train) == 1
    assert len(validation) == 9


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
