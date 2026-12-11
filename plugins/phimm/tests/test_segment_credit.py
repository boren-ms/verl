"""Check per-segment credit assignment from one parent ASR alignment."""

import pytest

from recipe.phimm.agentic.scoring import duration_weights
from recipe.phimm.reward.asr_metrics import measure
from recipe.phimm.reward.asr_vote import compute_score as vote_score
from recipe.phimm.reward.segment_credit import segment_counts, segment_measures, segment_vote_scores

REF = "alpha bravo charlie delta echo foxtrot"
# The effective train_librispeech reward of remax_2611s3a_v0d_sc4_2x.
VOTE = {
    "version": 2609,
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
}


def response(text, language="English"):
    return f"<src={language}><tgt={language}>\n<verbatim>{text}</verbatim>"


def counts(texts, deletion="adjacent", unit="word"):
    return [
        (c.n_hit, c.n_sub, c.n_del, c.n_ins)
        for c in segment_counts([response(t) for t in texts], REF, unit=unit, deletion=deletion)
    ]


@pytest.mark.parametrize("unit", ["word", "char"])
@pytest.mark.parametrize(
    "hyp", [REF, "alpha charlie delta echo", "alpha bravo bravo charlie zulu echo foxtrot golf", "", "delta"]
)
def test_single_segment_matches_parent_counts(hyp, unit):
    [single] = segment_counts([response(hyp)], REF, unit=unit)
    parent = measure(hyp, REF, unit=unit)
    assert (single.n_hit, single.n_sub, single.n_del, single.n_ins) == (
        parent.n_hit,
        parent.n_sub,
        parent.n_del,
        parent.n_ins,
    )


@pytest.mark.parametrize(
    ("sample", "greedy"),
    [
        (REF, "alpha charlie delta echo"),
        ("alpha charlie delta echo", REF),
        ("alpha bravo bravo charlie delta echo foxtrot", "alpha bravo charlie"),
        ("alpha zulu charlie delta echo foxtrot", "alpha bravo charlie delta echo foxtrot"),
    ],
)
def test_single_segment_reward_matches_parent_reward_bitwise(sample, greedy):
    greedy_parent = vote_score(response(greedy), REF, **VOTE)
    parent = vote_score(response(sample), REF, **VOTE, extra_info={"greedy_reward": greedy_parent})
    greedy_segments = segment_measures([response(greedy)], REF, **VOTE)
    scores, measures = segment_vote_scores([response(sample)], REF, greedy_segments, **VOTE)
    assert scores == [parent["score"]]
    for name in VOTE["measures"]:
        assert measures[0][name] == parent[name]


def test_errors_land_in_the_segment_that_made_them():
    # Substitution in segment 0, duplicated word inserted in segment 1.
    assert counts(["alpha zulu charlie", "delta delta echo foxtrot"]) == [(2, 1, 0, 0), (3, 0, 0, 1)]
    # A cross-segment repeat: the alignment cannot tell which copy is extra,
    # but the single insertion goes to one of the two segments that emitted it.
    repeat = counts(["alpha bravo charlie", "charlie delta echo foxtrot"])
    assert sorted(repeat) == [(2, 0, 0, 1), (4, 0, 0, 0)]
    # A deletion inside segment 1 belongs to segment 1 only.
    assert counts(["alpha bravo charlie", "delta foxtrot"]) == [(3, 0, 0, 0), (2, 0, 1, 0)]


def test_boundary_deletion_charges_both_neighbours_or_left():
    # Segment 1 drops its first word: ambiguous between the two segments.
    texts = ["alpha bravo charlie", "echo foxtrot"]
    assert counts(texts) == [(3, 0, 1, 0), (2, 0, 1, 0)]
    assert counts(texts, deletion="left") == [(3, 0, 1, 0), (2, 0, 0, 0)]


def test_empty_segment_cannot_score_a_free_reward():
    texts = ["alpha bravo", "", "echo foxtrot"]
    assert counts(texts) == [(2, 0, 2, 0), (0, 0, 2, 0), (2, 0, 2, 0)]
    measures = segment_measures([response(t) for t in texts], REF, **VOTE)
    assert measures[1]["word"] == 0.0 and measures[1]["n_ref"] == 2
    # The proposal's left rule leaves the empty segment with a perfect accuracy.
    left = segment_measures([response(t) for t in texts], REF, deletion="left", **VOTE)
    assert left[1]["word"] == 1.0 and left[1]["n_ref"] == 0


def test_leading_and_trailing_deletions_reach_outer_segments():
    assert counts(["", "charlie delta", "echo"]) == [(0, 0, 2, 0), (2, 0, 2, 0), (1, 0, 1, 0)]
    assert counts(["", "charlie delta", "echo"], deletion="left") == [(0, 0, 2, 0), (2, 0, 0, 0), (1, 0, 1, 0)]
    assert counts(["", "", ""]) == [(0, 0, 6, 0)] * 3


def test_left_attribution_partitions_parent_errors():
    texts = ["alpha zulu", "charlie charlie", "", "foxtrot golf"]
    joined = measure(" ".join(texts), REF)
    total = [sum(column) for column in zip(*counts(texts, deletion="left"), strict=True)]
    assert total == [joined.n_hit, joined.n_sub, joined.n_del, joined.n_ins]


def test_segment_rewards_follow_their_own_greedy_segments():
    greedy = [response("alpha bravo charlie"), response("delta echo foxtrot")]
    sample = [response("alpha bravo charlie"), response("delta foxtrot")]
    greedy_segments = segment_measures(greedy, REF, **VOTE)
    scores, measures = segment_vote_scores(sample, REF, greedy_segments, **VOTE)
    # Segment 0 is unchanged; segment 1 lost one of its three words. The
    # absolute lang/fmt votes add the same 0.05 * (1 + 1) / 2 to both.
    assert scores[0] == pytest.approx(0.05)
    word = -1 / 3
    assert scores[1] == pytest.approx((measures[1]["char"] - 1.0 + word + 0.2 * word + 0.1) / 2)
    assert measures[1]["word"] == pytest.approx(2 / 3)
    # The shared parent reward would split the same penalty over the whole parent.
    parent = vote_score(sample, REF, **VOTE, extra_info={"greedy_reward": vote_score(greedy, REF, **VOTE)})
    assert parent["score"] > scores[1]


def test_keyword_and_language_checks_are_per_segment():
    info = {"keywords": ["delta echo"], "language": "English"}
    texts = [response("alpha bravo charlie"), response("delta foxtrot", "French")]
    measures = segment_measures(texts, REF, **VOTE, extra_info=info)
    assert [m["word_kw"] for m in measures] == [1.0, pytest.approx(2 / 3)]
    assert [m["lang"] for m in measures] == [1.0, 0.0]
    assert [m["fmt"] for m in measures] == [1.0, 1.0]
    parent = vote_score(texts, REF, **VOTE, extra_info=info)
    assert parent["lang"] == sum(m["lang"] for m in measures) / 2


def test_accuracy_is_clipped_and_segment_count_must_match():
    measures = segment_measures([response("alpha zulu zulu zulu zulu zulu"), response("")], "alpha bravo", **VOTE)
    assert measures[0]["word"] == -1.0
    with pytest.raises(ValueError, match="2 segments"):
        segment_vote_scores([response("alpha")], REF, measures, **VOTE)
    with pytest.raises(ValueError, match="deletion"):
        segment_counts([response("alpha")], REF, deletion="right")
    with pytest.raises(ValueError, match="does not support"):
        segment_measures([response("alpha")], REF, measures={"keyword": {}})


@pytest.mark.parametrize("durations", [[7.5], [1.0, 3.0], [1.1, 2.0, 9.0, 4.4], [2, 2, 2]])
def test_duration_weights_average_one(durations):
    weights = duration_weights(durations)
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    assert weights == pytest.approx([len(durations) * d / sum(durations) for d in durations])
    if len(durations) == 1:
        assert weights == [1.0]


@pytest.mark.parametrize("durations", [[], [1.0, 0.0], [float("nan")]])
def test_duration_weights_reject_invalid_durations(durations):
    with pytest.raises(ValueError, match="positive durations"):
        duration_weights(durations)
