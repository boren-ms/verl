"""核验 D3 不改原消息、人数按实际窗重算，以及 600s 尾窗一致性。"""

import copy

import pytest

from vibevoice_asr.moss.format import window_plan
from vibevoice_asr.moss.speaker_count_prompt import add_speaker_count, count_speakers, window_count


def test_only_one_sentence_is_appended():
    messages = [
        {"role": "user", "content": [{"type": "audio", "audio": "window"}, {"type": "text", "text": "原提示。"}]}
    ]
    before = copy.deepcopy(messages)
    result = add_speaker_count(messages, 4)
    assert messages == before
    result[0]["content"][1]["text"] = "原提示。"
    assert result == messages
    assert add_speaker_count(messages, 4)[0]["content"][1]["text"] == "原提示。这段音频共有 4 位说话人。"


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_count_fails(count):
    with pytest.raises(ValueError):
        add_speaker_count([], count)


def test_counts_overlap_not_whole_session_or_midpoints():
    words = [
        (0, 10, "a", "hello"),
        (590, 610, "b", "word"),
        (610, 620, "c", "yes"),
        (100, 110, "d", ""),
        (600, 610, "e", "next"),
    ]
    assert count_speakers(words, 0, 600) == 2
    assert count_speakers(words, 600, 600) == 3


def test_tail_plan_matches_frozen_v2():
    assert window_plan(1400, 600, 300) == [(0, 600), (600, 800)]
    assert window_plan(1500, 600, 300) == [(0, 600), (600, 600), (1200, 300)]
    assert window_plan(200, 600, 300) == [(0, 200)]


def test_count_manifest_must_match_actual_window():
    plan = [{"index": 0, "offset": 0, "length": 600, "speakers": 4}]
    assert window_count(plan, 0, 0, 600) == 4
    with pytest.raises(ValueError):
        window_count(plan, 0, 0, 800)
