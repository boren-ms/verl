"""转换门检：1秒含等号、跨窗中点归属、交叠和编号。"""

from e1_reference import convert


def row(segments, source="ami_train", duration=10):
    return {
        "id": "test",
        "source": source,
        "audio_length": duration,
        "segments": [dict(start=s, end=e, speaker=p, text=t) for s, e, p, t in segments],
    }


def test_ami_gap_includes_exactly_one_second():
    target, _ = convert(row([(0, 1, "old9", "one"), (2, 3, "old9", "two"), (4.001, 5, "old9", "three")]))
    assert target == "[0.00][S01] one two[3.00][4.00][S01] three[5.00]"


def test_non_ami_does_not_merge_positive_gap():
    target, _ = convert(row([(0, 1, "old9", "一"), (1.5, 2, "old9", "二")], "alimeeting_train"))
    assert target == "[0.00][S01]一[1.00][1.50][S01]二[2.00]"


def test_first_occurrence_labels_and_overlapping_speakers():
    target, _ = convert(row([(2, 5, "a", "later"), (1, 3, "z", "first")]))
    assert target == "[1.00][S01] first[3.00][2.00][S02] later[5.00]"


def test_context_extends_turn_but_not_lexical_content():
    target, audit = convert(row([(-2, -1, "a", "outside"), (-0.5, 0.6, "a", "inside")]))
    assert target == "[0.00][S01] inside[0.60]"
    assert audit["visible_words"] == 1


def test_midpoint_exactly_at_end_belongs_to_next_window():
    target, audit = convert(row([(9.5, 10.5, "a", "next")]))
    assert target == ""
    assert audit["empty_or_subcentisecond_turns"] == [[9.5, 10.0, "a", ""]]


def test_only_event_reference_is_empty_target():
    target, audit = convert(row([(1, 2, "a", "[noise]")]))
    assert target == ""
    assert audit["empty_or_subcentisecond_turns"]


def test_annotation_removed_but_seed_letter_spelling_kept():
    target, _ = convert(row([(0, 1, "a", "X_M_L_ @'s MELP*'s")]))
    assert target == "[0.00][S01] X_M_L_ 's MELP 's[1.00]"
    target, _ = convert(row([(0, 1, "a", "&嗯&")], "aishell4_train"))
    assert target == "[0.00][S01]嗯[1.00]"
