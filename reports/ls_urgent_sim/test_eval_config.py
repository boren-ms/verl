"""回归六组LS都能经真实scorer计数，避免首轮漏配导致整批丢失。"""

from pathlib import Path

from hydra import compose, initialize_config_dir

from recipe.phimm.agentic.scoring import score_response


def test_six_ls_sources_use_official_english_scorer():
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(version_base=None, config_dir=str(root / "plugins/phimm/src/recipe/phimm/config")):
        config = compose(
            config_name="v2611_dev/urgent/eval_ls_urgent_seed",
            overrides=["hydra.searchpath=[file://" + str(root / "verl/trainer/config") + "]"],
        )
    sources = [entry.post_process.add_field.fields.data_source for entry in config.data.val_data]
    assert len(set(sources)) == 6
    for source in sources:
        assert config.reward_map[source] == config.reward_map.urgent2024
        result = score_response(
            config,
            {"data_source": source, "reward_model": {"ground_truth": "THE QUICK BROWN FOX"}},
            "THE QUICK BROWN FOX",
        )
        assert (result["n_err"], result["n_ref"]) == (0, 4)
