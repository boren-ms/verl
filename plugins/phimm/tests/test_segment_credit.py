"""Segment references from forced alignment and per-segment local ASR credit."""

import asyncio
import json

import pytest
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401, F811

from recipe.phimm.agentic.segment_credit import core_texts, credit_beta, segment_measures, segment_targets
from recipe.phimm.reward.asr_vote import compute_score as vote_score
from recipe.phimm.tools.align_segment_reference import (
    assign_segments,
    concatenation_matches,
    cut_times,
    finalize_record,
    hf_shuffle_indices,
    parse_segments,
    unit_char_spans,
)

REWARD = {
    "path": "recipe/phimm/reward/asr_vote.py",
    "name": "compute_score",
    "reward_kwargs": {
        "version": 2609,
        "text_norm": "identity",
        "reduce": {"mode": "average", "total": 2},
        "measures": {
            "char": {"delta": "abs", "beta": 1.0, "vote": "delta", "clip": [-2, 2]},
            "word": {"delta": "abs", "beta": 1.0, "vote": "delta", "clip": [-2, 2]},
            "word_del": {"delta": "abs", "beta": 0.2, "vote": "delta", "clip": [-2, 2]},
            "word_ins": {"delta": "abs", "beta": 0.1, "vote": "delta", "clip": [-2, 2]},
            "word_kw": {"delta": "abs", "beta": 0.2, "vote": "delta", "clip": [-2, 2]},
            "lang": {"score": "acc", "beta": 0.05, "vote": "abs", "clip": [-2, 2]},
            "fmt": {"score": "acc", "beta": 0.05, "vote": "abs", "clip": [-2, 2]},
        },
    },
}
KWARGS = REWARD["reward_kwargs"]


def response(text, language="English"):
    return f"<src={language}><tgt={language}>\n<verbatim>{text}</verbatim>"


def words(*items):
    return [{"text": text, "start": start, "end": end} for text, start, end in items]


# ---------------------------------------------------------------- alignment split


def test_parse_segments_and_cut_times_match_frame_slicing():
    row = {"audio_path": "['a.wav#0%:40%', 'a.wav#40%:75%', 'a.wav#75%:100%']"}
    parent, ranges = parse_segments(row)
    assert parent == "a.wav"
    assert ranges == [(0.0, 40.0), (40.0, 75.0), (75.0, 100.0)]
    assert cut_times(16001, 16000, ranges) == [int(16001 * 0.40) / 16000, int(16001 * 0.75) / 16000]
    nested = {"audio_path": ["c.audio!1:2#0.5:9.5#0%:30%", "c.audio!1:2#0.5:9.5#30%:100%"]}
    assert parse_segments(nested)[0] == "c.audio!1:2#0.5:9.5"
    with pytest.raises(ValueError):
        parse_segments({"audio_path": ["a.wav#0%:40%", "a.wav#50%:100%"]})
    with pytest.raises(ValueError):
        parse_segments({"audio_path": ["a.wav#0%:40%", "b.wav#40%:100%"]})


def test_aligner_units_map_back_to_verbatim_text():
    text = "Hello, it's listen-only mode."
    spans = unit_char_spans(text, ["Hello", "it's", "listen", "only", "mode"])
    assert [text[a : b + 1] for a, b in spans] == ["Hello", "it's", "listen", "only", "mode"]
    with pytest.raises(ValueError):
        unit_char_spans(text, ["Hello", "its"])


def test_two_segments_assign_by_midpoint_and_flag_crossing_words():
    text = "Good morning, everyone. Welcome to the call."
    aligned = words(
        ("Good", 0.0, 0.3),
        ("morning", 0.3, 0.8),
        ("everyone", 0.9, 1.6),
        ("Welcome", 1.7, 2.3),
        ("to", 2.3, 2.4),
        ("the", 2.4, 2.5),
        ("call", 2.5, 2.9),
    )
    result = assign_segments(text, aligned, [1.4], character_mode=False)
    # "everyone." spans the cut at 1.4 s; its midpoint 1.25 s keeps it in segment 1.
    assert result["segment_reference_texts"] == ["Good morning, everyone.", "Welcome to the call."]
    assert result["boundary_word_mask"] == [[False, False, True], [False, False, False, False]]
    assert result["segment_cut_crossing"] == [1]
    assert result["n_boundary_words"] == 1
    assert concatenation_matches(text, result["segment_reference_texts"], character_mode=False)


def test_three_segments_keep_punctuation_tokens_with_previous_word():
    text = "one two - three four five six"
    aligned = words(
        ("one", 0.0, 0.5),
        ("two", 0.5, 1.0),
        ("three", 1.2, 1.8),
        ("four", 2.1, 2.6),
        ("five", 2.6, 3.0),
        ("six", 3.1, 3.5),
    )
    result = assign_segments(text, aligned, [1.1, 3.05], character_mode=False)
    assert result["segment_reference_texts"] == ["one two -", "three four five", "six"]
    assert result["boundary_word_mask"] == [[False] * 3, [False] * 3, [False]]
    assert result["segment_cut_crossing"] == [0, 0]
    assert concatenation_matches(text, result["segment_reference_texts"], character_mode=False)


def test_character_languages_split_inside_unspaced_text():
    text = "你好世界。今天"
    aligned = words(
        ("你", 0.0, 0.2), ("好", 0.2, 0.4), ("世", 0.4, 0.7), ("界", 0.7, 0.9), ("今", 1.0, 1.2), ("天", 1.2, 1.4)
    )
    result = assign_segments(text, aligned, [0.6], character_mode=True)
    # "世" (0.4-0.7 s) crosses the cut; its midpoint 0.55 s keeps it in segment 1.
    assert result["segment_reference_texts"] == ["你好世", "界。今天"]
    assert result["boundary_word_mask"] == [[False, False, True], [False, False, False, False]]
    assert result["segment_cut_crossing"] == [1]
    assert concatenation_matches(text, result["segment_reference_texts"], character_mode=True)


def test_rebuild_rejects_rows_whose_segments_lose_words():
    selected = {"text": "a b", "audio_path": ["x#0%:50%", "x#50%:100%"]}
    record = {
        "status": "OK",
        "aligner_language": "English",
        "words": words(("a", 0.0, 0.4), ("c", 0.6, 1.0)),
        "cut_times_s": [0.5],
    }
    assert finalize_record(record, selected)["status"] == "ALIGN_FAILED"
    good = {**record, "words": words(("a", 0.0, 0.4), ("b", 0.6, 1.0))}
    assert finalize_record(good, selected)["segment_reference_texts"] == ["a", "b"]


def test_shuffle_selection_matches_hf_datasets():
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_dict({"i": list(range(50))}).shuffle(seed=47)
    assert ds["i"][:10] == hf_shuffle_indices(50, 47)[:10]


# ---------------------------------------------------------------- local credit


def info(refs, masks, crossing, language="English"):
    return {
        "language": language,
        "keywords": [],
        "segment_reference_texts": refs,
        "boundary_word_mask": masks,
        "segment_cut_crossing": crossing,
    }


def test_targets_require_consistent_references_and_masks():
    good = info(["a b", "c"], [[False, False], [False]], [0])
    assert segment_targets(good, 2)[1] == {
        "ref": "c",
        "mask": [False],
        "lead": 0,
        "trail": 0,
        "character_mode": False,
    }
    assert segment_targets(good, 3) is None
    assert segment_targets(info(["a b", "c"], [[False], [False]], [0]), 2) is None
    assert segment_targets(info(None, None, None), 2) is None
    assert segment_targets(good, 1) is None


def test_without_boundary_words_local_measures_equal_existing_scorer():
    targets = segment_targets(info(["the cat sat", "on the mat"], [[False] * 3, [False] * 3], [0]), 2)
    sampled, greedy = response("the cat sat"), response("the bat sat down")
    ours = segment_measures(sampled, targets[0], KWARGS, {"language": "English", "keywords": []})
    g = segment_measures(greedy, targets[0], KWARGS, {"language": "English", "keywords": []})
    expected = vote_score(
        sampled, "the cat sat", extra_info={"language": "English", "keywords": [], "greedy_reward": g}, **KWARGS
    )
    for name in KWARGS["measures"]:
        assert ours[name] == expected[name]
    from recipe.phimm.agentic.segment_credit import local_credit

    assert local_credit(ours, g, KWARGS) == expected["score"]


def test_boundary_words_and_edge_fragments_are_excluded():
    # Segment 1 owns the crossing word "everyone"; segment 2 hears its tail.
    targets = segment_targets(
        info(["good morning everyone", "welcome to the call"], [[False, False, True], [False] * 4], [1]), 2
    )
    hyp, ref, dropped = core_texts("good morning every", targets[0])
    assert (hyp, ref, dropped) == ("good morning", "good morning", 1)
    hyp, ref, dropped = core_texts("one welcome to the call", targets[1])
    assert (hyp, ref, dropped) == ("welcome to the call", "welcome to the call", 1)
    # At most crossing + 1 fragments are forgiven; real insertions further in still count.
    hyp, _, dropped = core_texts("x y z welcome to the call", targets[1])
    assert (hyp, dropped) == ("z welcome to the call", 2)
    # Errors on core words are still counted.
    measures = segment_measures(response("good evening every"), targets[0], KWARGS, {"language": "English"})
    assert measures["word"] == pytest.approx(0.5)


def test_long_replacement_at_boundary_word_keeps_the_edge_budget():
    # A long hallucination replacing the masked final word must not be dropped wholesale:
    # only crossing + 1 = 2 trailing unaligned tokens are forgiven.
    targets = segment_targets(
        info(["good morning everyone", "welcome to the call"], [[False, False, True], [False] * 4], [1]), 2
    )
    hyp, ref, dropped = core_texts("good morning every this is an arbitrarily long hallucination", targets[0])
    assert ref == "good morning"
    assert dropped == 3  # "every" (aligned to the boundary word) + 2 edge tokens
    assert hyp == "good morning this is an arbitrarily"


def test_composite_measures_are_rejected():
    targets = segment_targets(info(["a b", "c d"], [[False] * 2, [False] * 2], [0]), 2)
    with pytest.raises(ValueError, match="composite"):
        segment_measures(response("a b"), targets[0], {**KWARGS, "measures": {"word_lang": {}}}, {})


def test_three_segments_score_each_segment_against_its_own_reference():
    targets = segment_targets(info(["a b", "c d", "e f"], [[False] * 2, [False] * 2, [False] * 2], [0, 0]), 3)
    perfect = [
        segment_measures(response(t), target, KWARGS, {})
        for t, target in zip(["a b", "c d", "e f"], targets, strict=True)
    ]
    assert [m["word"] for m in perfect] == [1.0, 1.0, 1.0]
    wrong = segment_measures(response("c x"), targets[1], KWARGS, {})
    assert wrong["word"] == 0.5


def test_credit_beta_defaults_to_disabled():
    assert credit_beta(OmegaConf.create({})) == 0.0
    assert credit_beta(OmegaConf.create({"asr": {"segment_credit": {"enable": True, "beta": 0.5}}})) == 0.5
    assert credit_beta(OmegaConf.create({"asr": {"segment_credit": {"enable": False, "beta": 0.5}}})) == 0.0
    with pytest.raises(ValueError):
        credit_beta(OmegaConf.create({"asr": {"segment_credit": {"enable": True, "beta": -1}}}))


# ---------------------------------------------------------------- agent loop


@pytest.fixture
def credit_loop(multi_turn_loop):  # noqa: F811
    loop, rows, _ = multi_turn_loop
    loop.rollout_config.prompt_length = 512
    shared = info(["the cat sat", "on the mat"], [[False] * 3, [False] * 3], [0])
    for row in rows:
        row["data_source"] = "earnings_sc23"
        row["extra_info"] = dict(shared)
    loop.config = OmegaConf.merge(
        loop.config,
        {"rewards": {"train_librispeech": REWARD}, "reward_map": {"earnings_sc23": "train_librispeech"}},
    )
    hyps = {900: response("the cat sat"), 902: response("on a mat")}
    loop.tokenizer.decode = lambda tokens, **kwargs: hyps[tokens[0]]
    return loop, rows, hyps


def run_training(loop, rows, beta):
    loop.config.asr = {"segment_credit": {"enable": beta is not None, "beta": beta or 0.0}}
    sample = {**rows[0], "asr_segments": rows, "reward_model": {"ground_truth": "the cat sat on the mat"}}
    greedy_text, greedy = asyncio.run(loop.greedy_baseline(sample))
    extra = {**rows[0]["extra_info"], "greedy_reward": greedy}
    return greedy, asyncio.run(
        loop.run(
            {"logprobs": True},
            asr_validate=False,
            asr_segments=rows,
            reward_model={"ground_truth": "the cat sat on the mat"},
            extra_info=extra,
        )
    )


def test_beta_zero_matches_existing_shared_reward(credit_loop):
    loop, rows, _ = credit_loop
    greedy_off, outputs_off = run_training(loop, rows, None)
    greedy_zero, outputs_zero = run_training(loop, rows, 0.0)
    assert "segment_credit_greedy" not in greedy_off and "segment_credit_greedy" not in greedy_zero
    shared = outputs_off[0].reward_score
    assert [o.reward_score for o in outputs_off] == [shared, shared]
    assert [o.reward_score for o in outputs_zero] == [o.reward_score for o in outputs_off]
    assert [o.extra_fields["reward_extra_info"] for o in outputs_zero] == [
        o.extra_fields["reward_extra_info"] for o in outputs_off
    ]


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_positive_beta_adds_each_segments_own_credit(credit_loop, beta):
    loop, rows, hyps = credit_loop
    _, shared_outputs = run_training(loop, rows, None)
    # Greedy and sampled decodes share the mocked tokens: make greedy differ.
    original = loop.tokenizer.decode
    calls = {"n": 0}

    def decode(tokens, **kwargs):
        calls["n"] += 1
        # The first two decodes belong to the greedy baseline: perfect segment 2.
        if calls["n"] <= 2 and tokens[0] == 902:
            return response("on the mat")
        return original(tokens, **kwargs)

    loop.tokenizer.decode = decode
    greedy, outputs = run_training(loop, rows, beta)
    assert len(greedy["segment_credit_greedy"]) == 2
    first, second = (o.extra_fields["reward_extra_info"] for o in outputs)
    assert first["sc_local"] == pytest.approx(0.05)  # identical words; only absolute lang/fmt terms remain
    assert second["sc_local"] < 0  # sampled "on a mat" is worse than greedy "on the mat"
    shared = first["score"]
    for output, extra in zip(outputs, (first, second), strict=True):
        assert output.reward_score == pytest.approx(shared + beta * extra["sc_local"])
        assert extra["sc_reward"] == output.reward_score
        assert json.dumps(extra["sc_g_word"]) == "1.0"
