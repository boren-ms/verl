"""Resolved-key audit for the in-training M2 validation overlay (inval_m2.yaml)."""

import json

import pytest
from test_moss_r4_recipe import differences, load_recipe

INVAL_KEYS = {
    "data.moss_inval",
    "data.val_files",
    "data.val_batch_size",
    "actor_rollout_ref.rollout.custom.validation_response_length",
    "asr.moss.inval.enable",
    "asr.moss.inval.manifests",
    "asr.moss.inval.max_tokens",
    "trainer.val_before_train",
    "trainer.test_freq",
}


@pytest.mark.parametrize("arm", ["g1", "g4"])
def test_inval_overlay_changes_only_validation_keys(monkeypatch, arm):
    baseline = load_recipe(f"v2611_dev/moss/window_vote_r4_{arm}", monkeypatch)
    candidate = load_recipe(f"v2611_dev/moss/window_vote_r4_{arm}_inval", monkeypatch)
    changed = differences(baseline, candidate)
    assert set(changed) == INVAL_KEYS, json.dumps(changed, indent=2)
    inval = candidate["asr"]["moss"]["inval"]
    assert inval["enable"] is True and candidate["data"]["moss_inval"] is True
    assert (
        inval["manifests"]
        == candidate["data"]["val_files"]
        == [
            "/root/data/bmc/manifests/ami-dev.jsonl",
            "/root/data/bmc/manifests/davidai-test.jsonl",
        ]
    )
    # Same windows as the seed 600 s M2 baseline; no truncation below the training response length.
    assert (inval["window_seconds"], inval["min_tail_seconds"], inval["threshold"]) == (600.0, 300.0, 0.4)
    assert inval["max_tokens"] == candidate["data"]["max_response_length"] == 20480
    assert candidate["data"]["val_batch_size"] >= 63
    trainer = candidate["trainer"]
    assert trainer["val_before_train"] is True and trainer["test_freq"] == 100
    assert trainer["total_training_steps"] == 221  # validation at 0, 100, 200 and 221 (val_at_end)


@pytest.mark.parametrize("name", ["window_vote", "window_vote_v2", "window_vote_r4_g1", "window_vote_r4_g4"])
def test_inval_is_off_by_default(monkeypatch, name):
    config = load_recipe(f"v2611_dev/moss/{name}", monkeypatch)
    assert config["asr"]["moss"]["inval"]["enable"] is False
    assert config["data"]["moss_inval"] is False
    assert config["trainer"]["test_freq"] == -1
