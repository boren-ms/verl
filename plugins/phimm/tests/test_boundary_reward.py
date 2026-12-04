"""Exercise boundary-local errors, trajectory preservation, and V0 integration."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from recipe.phimm.reward.asr_boundary import compute_boundary_acc
from recipe.phimm.reward.asr_measure import compute_score
from recipe.phimm.reward.asr_vote import compute_score as vote_score


@pytest.mark.parametrize(
    ("segments", "reference", "expected"),
    [
        (["hello", "world"], "hello world", 1),
        (["hello", "wrong"], "hello world", 0),
        # Both sides wrong still count as just one incorrect boundary.
        (["wrong", "wrong"], "hello world", 0),
        (
            ["alpha bravo", "charlie delta echo foxtrot", "golf hotel"],
            "alpha bravo charlie delta echo foxtrot golf hotel",
            1,
        ),
        (
            ["alpha wrong", "charlie delta echo foxtrot", "golf hotel"],
            "alpha bravo charlie delta echo foxtrot golf hotel",
            0.5,
        ),
        (["wrong", "wrong", "wrong"], "alpha bravo charlie", 0),
        # Errors far from the boundary do not affect its reward.
        (
            ["wrong bravo charlie delta", "echo foxtrot golf wrong"],
            "alpha bravo charlie delta echo foxtrot golf hotel",
            1,
        ),
        # Insertions immediately before/after the cut.
        (["alpha bravo extra", "charlie delta"], "alpha bravo charlie delta", 0),
        (["alpha bravo", "extra charlie delta"], "alpha bravo charlie delta", 0),
        # Deleted words on either side leave a deletion gap at the cut.
        (["alpha", "charlie delta"], "alpha bravo charlie delta", 0),
        (["alpha bravo", "delta"], "alpha bravo charlie delta", 0),
        (["alpha", "delta"], "alpha bravo charlie delta", 0),
        (["alpha", "bravo"], "", 0),
        (["", "bravo"], "bravo", 0),
        (["alpha", ""], "alpha", 0),
        (["alpha", "", "bravo"], "alpha bravo", 0),
        (["", ""], "", 0),
        # No internal boundary, even if recognition itself is incorrect.
        (["wrong"], "alpha", 1),
        ([""], "alpha", 1),
    ],
)
def test_boundary_local_word_errors(segments, reference, expected):
    assert compute_boundary_acc(segments, reference, text_norm="identity") == expected


def test_window_size_and_normalization():
    segments = ["wrong bravo", "charlie delta"]
    reference = "alpha bravo charlie delta"
    assert compute_boundary_acc(segments, reference, window=1) == 1
    assert compute_boundary_acc(segments, reference, window=2) == 0
    assert compute_boundary_acc(["Hello,", "WORLD!"], "hello world") == 1
    assert compute_boundary_acc(["Hello,", "WORLD!"], "hello world", text_norm="identity") == 0
    assert compute_boundary_acc(["we have twenty", "one apples"], "we have twenty one apples") == 1
    assert compute_boundary_acc(["we have twenty", "one apples"], "we have 21 apples") == 1
    assert compute_boundary_acc(["we have twenty", "one apples"], "we have 22 apples") == 0


@pytest.mark.parametrize("window", [0, -1, True, 1.5, "2"])
def test_invalid_window_fails(window):
    with pytest.raises(ValueError, match="positive integer"):
        compute_boundary_acc(["hello", "world"], "hello world", window=window)


def test_reward_parser_keeps_response_boundaries_and_empty_segments():
    segments = ["<src=English><tgt=English>\n<verbatim>hello</verbatim>", "<nonspeech>", "world"]
    assert compute_score(segments, "hello world", measures={"bnd": {}}) == {
        "score": 0,
        "bnd": 0,
    }
    # Multiple language headers within one response are not trajectory cuts.
    single = "<src=English><tgt=English>\nhello\n<src=English><tgt=English>\nwrong"
    assert compute_score(single, "hello world", measures={"bnd": {}})["score"] == 1


def test_remax_boundary_delta_and_negative_error_representation():
    options = {"measures": {"bnd": {"vote": "delta"}}}
    baseline = vote_score(["hello", "wrong"], "hello world", **options)
    assert baseline == {"score": 0, "bnd": 0}
    result = vote_score(["hello", "world"], "hello world", extra_info={"greedy_reward": baseline}, **options)
    assert result == {"score": 1, "bnd": 1, "d_bnd": 1, "v_bnd": 1}
    assert vote_score(["hello", "wrong"], "hello world", measures={"bnd": {"score": "err"}}) == {
        "score": 0,
        "bnd": -1,
    }


def test_unrequested_boundary_metric_is_not_computed(monkeypatch):
    from recipe.phimm.reward import asr_boundary

    def fail(*args, **kwargs):
        raise AssertionError("Unrequested boundary alignment executed")

    monkeypatch.setattr(asr_boundary, "compute_boundary_acc", fail)
    assert compute_score(["hello", "world"], "hello world", measures={"word": {}})["score"] == 1


def test_v0_boundary_recipe_preserves_v0_and_routes_segmented_sources():
    directory = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx"
    # Read the core YAML directly so this CPU test needs no verl GPU imports.
    core_configs = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    overrides = [f"hydra.searchpath=[file://{core_configs}]"]
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        original = compose(config_name="remax_2611s3a_org_sc23_v0", overrides=overrides)
        config = compose(config_name="remax_2611s3a_org_sc23_v0_bnd", overrides=overrides)
    for key in ("data", "actor_rollout_ref", "asr"):
        assert OmegaConf.to_container(config[key]) == OmegaConf.to_container(original[key])
    for source in ("earnings_sc23", "fl_sc23", "fisher_sc23"):
        assert config.reward_map[source] == "train_asr_bnd"
    for source in ("earnings_org", "fl_org", "fisher_org", "noisy_ls", "aishell1_train_top10k"):
        assert config.reward_map[source] == original.reward_map[source]
    preset = config.rewards.train_asr_bnd.reward_kwargs
    assert preset.boundary_window == 2
    assert preset.reduce.total == 3
    assert config.trainer.total_training_steps == original.trainer.total_training_steps == 1050
    # Run the composed preset through both greedy and sampled reward paths.
    baseline = vote_score(["hello", "wrong"], "hello world", **preset)
    result = vote_score(["hello", "world"], "hello world", extra_info={"greedy_reward": baseline}, **preset)
    assert result["bnd"] == result["d_bnd"] == 1
    assert result["score"] > 0
