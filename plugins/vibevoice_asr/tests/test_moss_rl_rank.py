"""P5 average ranks, text guardrail boundaries, and unchanged v2 advantages."""

import numpy as np
import pytest
from scipy.stats import rankdata
from vibevoice_asr.moss.rl_adv import AdvantageConfig, valid_group_advantages
from vibevoice_asr.moss.rl_rank import group_rank_rewards, normalized_rank


@pytest.mark.parametrize("language,expected", [("English", "en"), ("Chinese", "zh"), ("en", "en")])
def test_training_language_names_use_frozen_normalizer(monkeypatch, language, expected):
    from vibevoice_asr import meeting_eval
    from vibevoice_asr.moss.rl_rank import _text_normalizer

    _text_normalizer.cache_clear()
    monkeypatch.setattr(meeting_eval, "QwenNormalizer", lambda path, language, char_level: (language, char_level))
    assert _text_normalizer("fixture", language) == (expected, expected == "zh")
    _text_normalizer.cache_clear()


def test_frozen_text_counting_and_empty_hypothesis(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("meeteval")
    from vibevoice_asr.moss import rl_rank

    monkeypatch.setattr(rl_rank, "_text_normalizer", lambda *arguments: lambda text: text.lower().split())
    row = {"language": "English", "segments": [{"start": 0, "end": 1, "speaker": "ref", "text": "one two"}]}
    hypothesis = [SimpleNamespace(start=0, end=1, speaker="hyp", text="one")]
    assert rl_rank.ranking_text_counts(row, 0, 2, hypothesis, "fixture") == {"rank_text_err": 1, "rank_text_len": 2}
    assert rl_rank.ranking_text_counts(row, 0, 2, [], "fixture") == {"rank_text_err": 2, "rank_text_len": 2}
    hypothesis.append(SimpleNamespace(start=2, end=2.1, speaker="hyp", text="extra"))
    assert rl_rank.ranking_text_counts(row, 0, 2, hypothesis, "fixture") == {"rank_text_err": 1, "rank_text_len": 2}
    row["segments"] = []
    assert rl_rank.ranking_text_counts(row, 0, 2, hypothesis, "fixture") == {"rank_text_err": 2, "rank_text_len": 0}


@pytest.mark.parametrize("variant", ["p5a", "p5b"])
def test_r6_recipe_changes_reward_only(monkeypatch, variant):
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    monkeypatch.setenv("MOSS_RL_MODEL", "/seed")
    monkeypatch.setenv("MOSS_RL_DATA", "/data.jsonl")
    directory = Path(__file__).resolve().parents[2] / "phimm/src/recipe/phimm/config/v2611_dev/moss"
    repository = Path(__file__).resolve().parents[3]
    searchpath = [f"hydra.searchpath=[file://{directory.parents[1]},file://{repository}/verl/trainer/config]"]
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        baseline = OmegaConf.to_container(compose(config_name="window_vote_v2", overrides=searchpath), resolve=False)
        candidate = OmegaConf.to_container(
            compose(config_name=f"window_vote_r6_{variant}", overrides=searchpath), resolve=False
        )
    moss = candidate["asr"]["moss"]
    assert moss.pop("reward_rank") == ("P5a" if variant == "p5a" else "P5b")
    assert moss.pop("reward_rank_qwen_eval_dir").endswith("/vvrepro/qwen2_audio_eval")
    assert candidate == baseline


def sample(der, errors, *, valid=True, reference=1, greedy_errors=10):
    return {
        "ref_s": reference,
        "miss_s": der,
        "fa_s": 0,
        "conf_s": 0,
        "rank_text_err": errors,
        "rank_text_len": 100,
        "rank_greedy_text_err": greedy_errors,
        "rank_greedy_text_len": 100,
        "invalid": int(not valid),
        "greedy_invalid": 0,
    }


@pytest.mark.parametrize(
    "values,expected", [([], []), ([1], [0]), ([1, 1, 3], [-0.5, -0.5, 1]), ([2, 2, 2], [0, 0, 0])]
)
def test_average_rank(values, expected):
    np.testing.assert_array_equal(normalized_rank(values), expected)


@pytest.mark.parametrize("variant,expected", [("P5a", [0, 0.25, -0.25]), ("P5b", [-1, 1, 0])])
def test_precheck_examples(variant, expected):
    infos = [sample(0.1, 12), sample(0.2, 9), sample(0.3, 9)]
    np.testing.assert_array_equal(group_rank_rewards(["one"] * 3, infos, variant), expected)


def test_guardrail_strict_relative_boundary():
    for errors, expected in [(10.1, [1, -1]), (10.1001, [-1, 1])]:
        infos = [sample(0.1, errors), sample(0.2, 10)]
        np.testing.assert_array_equal(group_rank_rewards(["one"] * 2, infos, "P5b"), expected)


def test_all_risky_still_ordered_by_der_and_ties_average():
    infos = [sample(0.1, 12), sample(0.1, 13), sample(0.3, 11)]
    np.testing.assert_array_equal(group_rank_rewards(["one"] * 3, infos, "P5b"), [0.5, 0.5, -1])


@pytest.mark.parametrize("variant", ["P5a", "P5b"])
def test_interleaved_groups_invalid_and_empty(variant):
    infos = [sample(0.1, 8), sample(0.2, 8, reference=0), sample(0, 0, valid=False), sample(0.3, 12)]
    rewards = group_rank_rewards(["one", "empty", "one", "one"], infos, variant)
    np.testing.assert_array_equal(rewards, [1, 0, 0, -1])
    advantages, keep, _ = valid_group_advantages(
        ["one", "empty", "one", "one"],
        rewards.tolist(),
        [True, True, False, True],
        [True] * 4,
        AdvantageConfig(mode="valid_group"),
    )
    np.testing.assert_array_equal(advantages, [1, 0, 0, -1])
    np.testing.assert_array_equal(keep, [True, False, False, True])


@pytest.mark.parametrize("variant", ["P5a", "P5b"])
def test_positive_greedy_errors_required(variant):
    with pytest.raises(ValueError, match="positive greedy text errors"):
        group_rank_rewards(["one"] * 2, [sample(0.1, 1, greedy_errors=0)] * 2, variant)


def test_reference_mismatch_rejected():
    with pytest.raises(ValueError, match="disagree"):
        group_rank_rewards(["one"] * 2, [sample(0.1, 2), sample(0.2, 3, reference=2)], "P5b")


@pytest.mark.parametrize("variant", ["P5a", "P5b"])
def test_exact_precheck_rank_formula_over_random_groups(variant):
    rng = np.random.default_rng(20261221)
    for count in (1, 2, 8, 16):
        for _ in range(100):
            ders = rng.integers(0, 5, size=count) / 10
            rates = rng.integers(0, 20, size=count) / 100
            infos = [sample(float(der), float(rate * 100)) for der, rate in zip(ders, rates, strict=True)]
            if count == 1:
                expected = np.zeros(1)
            elif variant == "P5a":
                expected = 0.5 * (2 * (rankdata(-ders, method="average") - 1) / (count - 1) - 1)
                expected += 0.5 * (2 * (rankdata(-rates, method="average") - 1) / (count - 1) - 1)
            else:
                keys = [(not bool(rate > 1.01 * 0.1), -der) for rate, der in zip(rates, ders, strict=True)]
                ordered = {key: index for index, key in enumerate(sorted(set(keys)))}
                expected = 2 * (rankdata([ordered[key] for key in keys], method="average") - 1) / (count - 1) - 1
            np.testing.assert_allclose(group_rank_rewards(["one"] * count, infos, variant), expected, atol=1e-15)
