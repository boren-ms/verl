import numpy as np
import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.memory import (
    GAP_S,
    PREFIX_GAP_S,
    Exemplar,
    SessionMemory,
    build_prefix,
    map_window,
    replay,
    select_exemplars,
)

SR = 100  # tiny sample rate keeps arrays readable


def seg(a, b, spk, text="x"):
    return Segment(a, b, spk, text)


# ---------------- exemplar selection ----------------


def test_select_prefers_longest_clean_piece_and_crops_to_6s():
    history = [
        seg(0, 4, "S01"),
        seg(5, 15, "S01"),  # 10 s, overlapped by S02 on [5, 7] -> clean piece [7, 15] = 8 s
        seg(5, 7, "S02"),
        seg(16, 20, "S02"),
    ]
    ex, stats = select_exemplars(history)
    assert [e.speaker for e in ex] == ["S01", "S02"]
    # S01: longest clean piece [7, 15] centre-cropped to 6 s
    assert (ex[0].src_start, ex[0].src_end) == (8.0, 14.0)
    # S02: [16, 20] (the [5, 7] piece overlaps S01 entirely)
    assert (ex[1].src_start, ex[1].src_end) == (16.0, 20.0)
    assert stats == {"short": 0, "skipped": 0, "dropped_over_max": 0}


def test_select_short_and_skipped_speakers():
    history = [seg(0, 10, "S01"), seg(11, 12.5, "S02"), seg(2, 2.5, "S03")]
    ex, stats = select_exemplars(history)
    # S03 lies fully inside S01 -> no clean audio; S02 only 1.5 s -> short fallback
    assert [e.speaker for e in ex] == ["S01", "S02"]
    assert ex[1].short and not ex[0].short
    assert stats["short"] == 1 and stats["skipped"] == 1


def test_select_caps_at_8_keeping_most_recent_in_global_order():
    history = [seg(10 * k, 10 * k + 4, f"S{k + 1:02d}") for k in range(10)]
    ex, stats = select_exemplars(history)
    assert [e.speaker for e in ex] == [f"S{k:02d}" for k in range(3, 11)]
    assert stats["dropped_over_max"] == 2


# ---------------- prefix concatenation ----------------


def test_build_prefix_layout():
    wav = np.arange(3000, dtype=np.float32)  # 30 s at SR=100
    ex = [Exemplar("S01", 1.0, 4.0), Exemplar("S02", 10.0, 15.0)]
    prefix, placed, plen = build_prefix(wav, SR, ex)
    # 3 s + 0.5 s + 5 s + 1 s
    assert plen == pytest.approx(3 + GAP_S + 5 + PREFIX_GAP_S)
    assert len(prefix) == int(round(plen * SR))
    assert (placed[0].pos_start, placed[0].pos_end) == (0.0, 3.0)
    assert (placed[1].pos_start, placed[1].pos_end) == (3.5, 8.5)
    np.testing.assert_array_equal(prefix[:300], wav[100:400])
    assert not prefix[300:350].any()  # 0.5 s silence
    np.testing.assert_array_equal(prefix[350:850], wav[1000:1500])
    assert not prefix[850:].any() and len(prefix[850:]) == 100  # 1 s silence


def test_build_prefix_empty():
    prefix, placed, plen = build_prefix(np.zeros(10, np.float32), SR, [])
    assert len(prefix) == 0 and placed == [] and plen == 0.0


# ---------------- speaker mapping and time conversion ----------------

PLACED = [Exemplar("S01", 0, 3, 0.0, 3.0), Exemplar("S02", 0, 5, 3.5, 8.5)]
PLEN = 9.5


def test_map_window_follows_prefix_order_and_converts_time():
    raw = (
        "[0.10][S01]a[2.90]"  # exemplar 1
        "[3.60][S02]b[8.40]"  # exemplar 2
        "[10.00][S02]c[12.00]"  # window, known speaker S02
        "[12.50][S03]d[14.50]"  # window, new speaker
        "[15.00][S01]e[16.00]"
    )
    m = map_window(raw, exemplars=PLACED, prefix_len=PLEN, window_offset=180.0, next_global=3)
    assert m.exemplar_local == ["S01", "S02"]
    assert m.followed == [True, True] and m.literal_followed == [True, True]
    assert m.local_to_global == {"S01": "S01", "S02": "S02", "S03": "S03"}
    assert m.next_global == 4
    assert [(s.start, s.end, s.speaker, s.text) for s in m.segments] == [
        (180.5, 182.5, "S02", "c"),
        (183.0, 185.0, "S03", "d"),
        (185.5, 186.5, "S01", "e"),
    ]
    assert m.counts["dropped_prefix_segments"] == 2


def test_map_window_swapped_local_labels_still_map_by_position():
    # the model calls exemplar 1 "S02" and exemplar 2 "S01": order not followed, mapping by position
    raw = "[0.10][S02]a[2.90][3.60][S01]b[8.40][10.00][S01]c[12.00][13.00][S02]d[14.00]"
    m = map_window(raw, exemplars=PLACED, prefix_len=PLEN, window_offset=90.0, next_global=3)
    assert m.exemplar_local == ["S02", "S01"]
    assert m.literal_followed == [False, False]
    assert m.followed == [True, True]  # first-appearance order still matches positions
    assert [(s.speaker, s.text) for s in m.segments] == [("S02", "c"), ("S01", "d")]


def test_map_window_majority_multi_empty_and_collision():
    raw = (
        "[0.10][S01]a[1.00]"  # exemplar 1: S01 0.9 s
        "[1.00][S02]b[3.00]"  # exemplar 1: S02 2.0 s -> majority S02 (multi)
        "[3.60][S02]c[8.40]"  # exemplar 2 also S02 (4.8 s > 2.0 s) -> collision, exemplar 2 wins
        "[10.00][S01]d[11.00]"
        "[11.00][S02]e[12.00]"
    )
    m = map_window(raw, exemplars=PLACED, prefix_len=PLEN, window_offset=0.0, next_global=3)
    assert m.exemplar_local == ["S02", "S02"]
    assert m.counts["multi"] == 1 and m.counts["collision"] == 1
    assert m.local_to_global["S02"] == "S02"
    assert m.local_to_global["S01"] == "S03"  # unmapped local speaker -> new global id
    assert m.followed == [False, True]

    m2 = map_window("[10.00][S01]x[11.00]", exemplars=PLACED, prefix_len=PLEN, window_offset=0.0, next_global=3)
    assert m2.counts["empty"] == 2 and m2.exemplar_local == [None, None]
    assert m2.followed == [False, False]
    assert m2.local_to_global == {"S01": "S03"}


def test_map_window_straddling_segment_is_clipped():
    raw = "[0.10][S01]a[2.90][3.60][S02]b[8.40][9.00][S01]c[12.00]"  # midpoint 10.5 > 9.5
    m = map_window(raw, exemplars=PLACED, prefix_len=PLEN, window_offset=90.0, next_global=3)
    assert [(s.start, s.end) for s in m.segments] == [(90.0, 92.5)]
    assert m.counts["clipped_straddle"] == 1


def test_first_window_without_prefix_numbers_by_appearance():
    m = map_window(
        "[1.00][S02]a[2.00][3.00][S01]b[4.00]", exemplars=[], prefix_len=0.0, window_offset=0.0, next_global=1
    )
    assert m.local_to_global == {"S02": "S01", "S01": "S02"}
    assert m.followed == [] and m.next_global == 3


# ---------------- sequential session + replay ----------------


def test_session_memory_end_to_end_and_replay():
    wav = np.random.default_rng(0).standard_normal(200 * SR).astype(np.float32)
    plan = [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)]
    mem = SessionMemory(wav, SR, plan)
    x0 = mem.next_input()
    assert len(x0) == 90 * SR
    mem.consume("[1.00][S01]a[6.00][7.00][S02]b[11.00]")
    x1 = mem.next_input()
    # prefix: S01 [1, 6] (5 s) + 0.5 + S02 [7, 11] (4 s) + 1 s = 10.5 s
    assert len(x1) == int(round((10.5 + 90) * SR))
    np.testing.assert_array_equal(x1[:500], wav[100:600])
    w1 = mem.consume("[0.20][S01]p[4.80][5.60][S02]q[9.40][11.50][S02]r[15.50][20.00][S03]s[30.00]")
    assert w1["local_to_global"] == {"S01": "S01", "S02": "S02", "S03": "S03"}
    assert w1["followed"] == [True, True]
    mem.next_input()
    mem.consume("[0.00][S01]z[1.00]")
    assert mem.done()
    segs = [(s.start, s.end, s.speaker) for s in mem.segments]
    assert segs[:2] == [(1.0, 6.0, "S01"), (7.0, 11.0, "S02")]
    assert segs[2:4] == [(91.0, 95.0, "S02"), (99.5, 109.5, "S03")]
    assert replay(mem.windows) == mem.segments


def test_m1_mode_has_no_prefix():
    wav = np.zeros(200 * SR, np.float32)
    mem = SessionMemory(wav, SR, [(0.0, 90.0), (90.0, 90.0)], use_memory=False)
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00]")
    assert len(mem.next_input()) == 90 * SR


def test_convert_row_m3_uses_replayed_global_speakers():
    import json

    from vibevoice_asr.moss.convert import convert_row

    wav = np.random.default_rng(1).standard_normal(100 * SR).astype(np.float32)
    mem = SessionMemory(wav, SR, [(0.0, 90.0), (90.0, 10.0)])
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00]", generated_tokens=5, truncated=False)
    mem.next_input()
    mem.consume("[0.10][S01]b[4.90][6.20][S02]c[8.00][9.00][S01]d[10.00]", generated_tokens=7, truncated=False)
    row = {
        "id": "s",
        "mode": "m3",
        "window_seconds": 90.0,
        "windows": mem.windows,
        "generate_s": 1.0,
        "duration": 100.0,
    }
    out = convert_row(row)
    segs = json.loads(out["raw_response"])
    # prefix: 5 s clip + 1 s gap = 6 s; "b" is in the prefix and dropped
    assert [(s["Start"], s["End"], s["Speaker"], s["Content"]) for s in segs] == [
        (1.0, 6.0, "S01", "a"),
        (90.2, 92.0, "S02", "c"),
        (93.0, 94.0, "S01", "d"),
    ]
    assert out["n_speakers"] == 2 and out["generated_tokens"] == 12
    row["windows"][1]["local_to_global"] = {"S01": "S09"}
    with pytest.raises(ValueError):
        convert_row(row)
