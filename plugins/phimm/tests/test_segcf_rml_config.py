"""冻结 rmL 八组的数据、奖励与段级 mini-batch 约束。"""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).parents[1] / "src/recipe/phimm/config"
EXPERIMENTS = CONFIG / "v2611_dev/earnings/prompt_ctx"


@pytest.mark.parametrize("count,batch", [(10, 80), (20, 44)])
def test_rml_base_keeps_segment_mini_and_rs6_source_budgets(count, batch):
    path = EXPERIMENTS / f"remax_2611s3a_org_rmlrs{count}_v2d_eurs_noctx.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["data"]["train_batch_size"] == batch
    assert config["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 128
    assert config["actor_rollout_ref"]["rollout"]["n"] == 8
    assert config["actor_rollout_ref"]["actor"]["optim"] == {
        "lr": 2.4e-6,
        "lr_scheduler_type": "constant",
    }
    assert config["trainer"]["total_training_steps"] == 1367
    assert config["asr"]["expected_training_steps"] == 1367
    assert config["asr"]["context_aware"]["training_source"] == "none"
    assert config["asr"]["segment_cf"] == {"enable": False}
    assert [entry["sample"] for entry in config["data"]["mix"][0]["datasource"]] == [
        24868,
        22481,
        2712,
        1928,
        25995,
        25994,
        20424,
        10000,
        11000,
        11000,
        9435,
        9219,
    ]


@pytest.mark.parametrize("count", [10, 20])
def test_rml_data_splits_share_whole_parent_manifests(count):
    directory = CONFIG / f"data/train_data/offline_audio/split/segcf_rmlrs{count}"
    parents = []
    for path in directory.glob("*.yaml"):
        for dataset in yaml.safe_load(path.read_text()):
            assert "random_segment_count" not in dataset["post_process"]["verl_format"].get("extra_keys", [])
            if "_rml_org.jsonl.gz" not in dataset["jsonl_paths"]:
                assert dataset["post_process"]["add_field"]["fields"]["data_source"] == "fl_org"
                continue
            parents.append(dataset["jsonl_paths"].rsplit("/", 1)[1])
            assert dataset["pre_process"]["random_split"] == {
                "count": [count, count],
                "seed": 42,
                "mode": "even_jitter",
                "jitter": 0.2,
                "num_proc": 1,
            }
            assert "text" not in dataset.get("post_process", {})
    assert sorted(parents) == [name + "_rml_org.jsonl.gz" for name in ["earnings", "fisher", "fl", "ml1k", "quartr"]]


@pytest.mark.parametrize("count", [10, 20])
@pytest.mark.parametrize("counterfactual,large_batch", [(True, False), (False, True), (True, True)])
def test_rml_reward_batch_variants_change_only_requested_fields(count, counterfactual, large_batch):
    prefix = f"remax_2611s3a_org_rmlrs{count}_v2d_eurs_"
    label = ("segcf_a0_" if counterfactual else "") + ("b128_" if large_batch else "") + "noctx"
    config = yaml.safe_load((EXPERIMENTS / (prefix + label + ".yaml")).read_text())
    assert config["defaults"] == [prefix + "noctx@_global_", "_self_"]
    assert set(config) == {"defaults", "trainer"} | ({"asr"} if counterfactual else set()) | (
        {"data"} if large_batch else set()
    )
    if counterfactual:
        assert config["asr"]["segment_cf"] == {"enable": True, "alpha": 0.0, "beta": 1.0, "single_segment": False}
    if large_batch:
        assert config["data"] == {"train_batch_size": 128}
