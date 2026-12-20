"""G5 = G1 with the LoRA synced to vLLM as an adapter: only lora.merge and name/path keys differ."""

import json

from test_moss_r4_recipe import differences, load_recipe


def test_g5_differs_from_g1_only_in_merge_and_names(monkeypatch):
    baseline = load_recipe("v2611_dev/moss/window_vote_r4_g1", monkeypatch)
    candidate = load_recipe("v2611_dev/moss/window_vote_r4_g5", monkeypatch)
    changed = differences(baseline, candidate)
    names = {
        "actor_rollout_ref.rollout.trace.experiment_name",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
    }
    assert set(changed) == {"actor_rollout_ref.model.lora.merge"} | names, json.dumps(changed, indent=2)
    assert changed["actor_rollout_ref.model.lora.merge"] == [True, False]
    model = candidate["actor_rollout_ref"]["model"]
    assert (model["lora_rank"], model["lora_alpha"]) == (320, 640)


def test_g5_inval_differs_from_g1_inval_only_in_merge_and_names(monkeypatch):
    baseline = load_recipe("v2611_dev/moss/window_vote_r4_g1_inval", monkeypatch)
    candidate = load_recipe("v2611_dev/moss/window_vote_r4_g5_inval", monkeypatch)
    changed = differences(baseline, candidate)
    assert changed.pop("actor_rollout_ref.model.lora.merge") == [True, False]
    allowed = {
        "actor_rollout_ref.rollout.trace.experiment_name",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
    }
    assert set(changed) == allowed, json.dumps(changed, indent=2)
