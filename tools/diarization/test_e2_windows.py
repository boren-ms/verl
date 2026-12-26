"""核验获批前缀窗覆盖、尾窗合并和短会话，不改变 offset0。"""

import pytest
from vibevoice_asr.moss.format import window_plan


@pytest.mark.parametrize("offset", [0, 200, 400])
@pytest.mark.parametrize("duration", [0, 100, 200, 400, 600, 800, 1400, 1500, 1600])
def test_offsets_cover_audio_once(duration, offset):
    plan = window_plan(duration, 600, 300, offset)
    cursor = 0
    for start, length in plan:
        assert start == cursor
        assert length > 0
        cursor += length
    assert cursor == duration
    if offset and duration:
        assert plan[0] == (0, min(offset, duration))


def test_prefix_and_tail_are_independent():
    assert window_plan(1400, 600, 300, 200) == [(0, 200), (200, 600), (800, 600)]
    assert window_plan(1400, 600, 300, 400) == [(0, 400), (400, 600), (1000, 400)]
    assert window_plan(1600, 600, 300, 200) == [(0, 200), (200, 600), (800, 800)]
    assert window_plan(1400, 600, 300) == [(0, 600), (600, 800)]
