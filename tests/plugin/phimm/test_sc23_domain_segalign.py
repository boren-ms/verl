from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest


@pytest.fixture
def configs():
    import recipe.phimm.main_asr_remax

    root = Path(__file__).resolve().parents[3]
    directory = root / "plugins/phimm/src/recipe/phimm/config"
    trainer_config = root / "verl/trainer/config"
    overrides = [f"hydra.searchpath=[file://{trainer_config}]"]
    prefix = "v2611_dev/earnings/prompt_ctx/"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        baseline = compose(config_name=prefix + "remax_2611s3a_org_sc23_v2d_eurs", overrides=overrides)
        candidate = compose(config_name=prefix + "remax_2611s3a_org_only_v2d_eurs_domain_segalign", overrides=overrides)
    return baseline, candidate


def test_domain_budgets_single_segments_and_update_budget(configs):
    baseline, candidate = configs
    entries = candidate.data.mix[0].datasource
    assert {entry.name: entry.sample for entry in entries} == {
        "earnings_org": 80097,
        "fl_org": 6568,
        "fisher_org": 91001,
        "noisy_ls": 20424,
        "aishell1_train_top10k": 10000,
        "ml1k_org": 38490,
        "quartr_b2_1st74_org": 32388,
    }
    original = {entry.name: 42 + index for index, entry in enumerate(baseline.data.mix[0].datasource)}
    assert {entry.name: entry.shuffle_seed for entry in entries} == {entry.name: original[entry.name] for entry in entries}
    assert sum(entry.sample for entry in entries) == candidate.asr.expected_training_rows == 278968
    assert candidate.data.train_batch_size == candidate.data.gen_batch_size == 204
    assert candidate.actor_rollout_ref.actor.ppo_mini_batch_size == 128
    assert candidate.actor_rollout_ref.rollout.n == 8
    assert 278968 // 204 == candidate.asr.expected_training_steps == candidate.trainer.total_training_steps == 1367
    assert candidate.trainer.total_epochs == candidate.trainer.nnodes == 1
    assert candidate.trainer.n_gpus_per_node == 8
    groups = OmegaConf.to_container(candidate.data.train_data, resolve=True)
    sources = {
        manifest["post_process"]["add_field"]["fields"]["data_source"]
        for group in groups
        for manifest in (group if isinstance(group, list) else [group])
    }
    assert sources == {entry.name for entry in entries}
    assert set(candidate.reward_map) == {key for key in baseline.reward_map if not key.endswith("_sc23")}
    assert not any("sc23" in source for source in sources)
    assert {key: value for key, value in baseline.reward_map.items() if not key.endswith("_sc23")} == dict(
        candidate.reward_map
    )
    assert candidate._fl_org_only_train[0] == baseline._split_fl_train[0]
    assert candidate._fl_org_only_train[0].add_task_info.target_only is False


def test_scientific_configuration_is_preserved(configs):
    baseline, candidate = configs
    for key in ("algorithm", "rewards", "validation_baseline"):
        if baseline.get(key) is None:
            assert candidate.get(key) is None
        else:
            assert OmegaConf.to_container(baseline[key], resolve=True) == OmegaConf.to_container(
                candidate[key], resolve=True
            )
    for key in ("model", "ref"):
        assert OmegaConf.to_container(baseline.actor_rollout_ref[key], resolve=True) == OmegaConf.to_container(
            candidate.actor_rollout_ref[key], resolve=True
        )
    assert OmegaConf.to_container(baseline.asr.context_aware, resolve=True) == OmegaConf.to_container(
        candidate.asr.context_aware, resolve=True
    )
    assert OmegaConf.to_container(baseline.data.val_data, resolve=True) == OmegaConf.to_container(
        candidate.data.val_data, resolve=True
    )
    assert baseline.actor_rollout_ref.actor.optim.lr == candidate.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert baseline.actor_rollout_ref.rollout.seed == candidate.actor_rollout_ref.rollout.seed == 0
    assert baseline.data.get("seed") == candidate.data.get("seed")
