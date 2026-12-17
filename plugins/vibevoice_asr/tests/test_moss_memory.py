import numpy as np
import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.memory import (
    GAP_S,
    PREFIX_GAP_S,
    Exemplar,
    MemoryConfig,
    SessionMemory,
    SpeakerBank,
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


# ---------------- M3b: 2 s silences, no short clips, CAM++ fallback ----------------

# fake CAM++: a region of constant amplitude a embeds to VEC[a]
VEC = {1: [1.0, 0.0, 0.0], 2: [0.0, 1.0, 0.0], 3: [0.0, 0.0, 1.0], 4: [0.6, 0.8, 0.0]}


def fake_embed(chunk):
    return np.array(VEC[int(round(float(np.abs(chunk).mean())))])


def painted(seconds, regions):
    wav = np.zeros(seconds * SR, np.float32)
    for a, b, amp in regions:
        wav[int(a * SR) : int(b * SR)] = amp
    return wav


def test_m3b_config_values():
    c = MemoryConfig.m3b()
    assert (c.gap_s, c.prefix_gap_s, c.short_fallback, c.campplus_fallback) == (2.0, 2.0, False, True)
    assert (c.link_threshold, c.fallback_speech_s) == (0.4, 1.0)
    assert MemoryConfig.m3() == MemoryConfig(0.5, 1.0, True, False, 0.4, 1.0)


def test_m3b_prefix_has_2s_silences():
    wav = np.arange(3000, dtype=np.float32)
    ex = [Exemplar("S01", 1.0, 4.0), Exemplar("S02", 10.0, 15.0)]
    prefix, placed, plen = build_prefix(wav, SR, ex, gap_s=2.0, prefix_gap_s=2.0)
    assert plen == pytest.approx(3 + 2 + 5 + 2)
    assert (placed[1].pos_start, placed[1].pos_end) == (5.0, 10.0)
    np.testing.assert_array_equal(prefix[:300], wav[100:400])
    assert not prefix[300:500].any()  # 2 s between clips
    np.testing.assert_array_equal(prefix[500:1000], wav[1000:1500])
    assert not prefix[1000:].any() and len(prefix[1000:]) == 200  # 2 s before the window


def test_m3b_skips_short_speaker_until_a_3s_clip_exists():
    history = [seg(0, 10, "S01"), seg(11, 12.5, "S02")]
    ex, stats = select_exemplars(history, short_fallback=False)
    assert [e.speaker for e in ex] == ["S01"] and stats == {"short": 0, "skipped": 1, "dropped_over_max": 0}
    # a later window gives S02 a 3.5 s clean piece -> it enters the prefix
    ex, stats = select_exemplars(history + [seg(95, 98.5, "S02")], short_fallback=False)
    assert [(e.speaker, e.src_start, e.src_end, e.short) for e in ex] == [
        ("S01", 2.0, 8.0, False),
        ("S02", 95.0, 98.5, False),
    ]
    assert stats["skipped"] == 0


def test_m3b_session_prefix_layout():
    wav = np.random.default_rng(2).standard_normal(200 * SR).astype(np.float32)
    mem = SessionMemory(wav, SR, [(0.0, 90.0), (90.0, 90.0)], config=MemoryConfig.m3b(), embed=lambda c: np.ones(3))
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00][7.00][S02]b[8.50]")  # S02 has only 1.5 s
    x1 = mem.next_input()
    # prefix: S01 [1, 6] (5 s) + 2 s; S02 skipped (no 3 s clip)
    assert len(x1) == int(round((5 + 2 + 90) * SR))
    assert mem._pending["select_stats"]["skipped"] == 1
    assert [e.speaker for e in mem._pending["exemplars"]] == ["S01"]


def _bank(wav):
    bank = SpeakerBank(fake_embed, wav, SR, threshold=0.4, min_speech_s=1.0)
    # S01 spoke with amplitude 1, S02 with amplitude 2, S03 with amplitude 4 (cos(S03, amp 1) = 0.6)
    bank.update([seg(0, 5, "S01"), seg(6, 10, "S02"), seg(11, 15, "S03")], 0.0, 90.0)
    return bank


WAV_B = painted(
    200,
    [(0, 5, 1), (6, 10, 2), (11, 15, 4), (100, 104, 2), (110, 110.6, 3), (120, 124, 3), (130, 135, 1), (140, 143, 1)],
)
PLACED_1 = [Exemplar("S01", 0, 3, 0.0, 3.0)]
PLEN_1 = 5.0  # 3 s clip + 2 s


def _map(raw, bank):
    return map_window(
        raw,
        exemplars=PLACED_1,
        prefix_len=PLEN_1,
        window_offset=90.0,
        next_global=4,
        resolve=lambda u, segs, occ: bank.resolve(u, segs, occ, 90.0, 180.0),
    )


def test_m3b_fallback_merges_unmapped_speaker_into_best_global():
    bank = _bank(WAV_B)
    # exemplar 1 -> local S01 -> S01; local S02 speaks at 100-104 s (amplitude 2 -> S02, cos 1.0)
    m = _map("[0.10][S01]a[2.90][15.00][S02]b[19.00]", bank)
    assert m.local_to_global == {"S01": "S01", "S02": "S02"}
    (r,) = m.fallback
    assert (r["local"], r["assigned"], r["reason"], r["best"]) == ("S02", "S02", "merged", "S02")
    assert r["speech_s"] == pytest.approx(4.0) and r["sims"]["S02"] == pytest.approx(1.0)
    assert m.next_global == 4 and [s.speaker for s in m.segments] == ["S02"]


def test_m3b_fallback_new_id_below_threshold_or_short_speech():
    bank = _bank(WAV_B)
    # local S02: 4 s of amplitude 3 (cos 0 with everyone) -> new; local S03: 0.6 s -> new without embedding
    m = _map("[0.10][S01]a[2.90][25.00][S03]c[25.60][35.00][S02]b[39.00]", bank)
    assert [(r["local"], r["assigned"], r["reason"]) for r in m.fallback] == [
        ("S03", None, "short"),
        ("S02", None, "below_threshold"),
    ]
    assert m.fallback[0]["sims"] == {}
    assert m.local_to_global == {"S01": "S01", "S03": "S04", "S02": "S05"}
    assert m.next_global == 6


def test_m3b_fallback_never_reuses_a_global_already_mapped_in_this_window():
    bank = _bank(WAV_B)
    # local S02 speaks at 130-135 s with amplitude 1: best match S01 (cos 1.0) is taken by the prefix
    # mapping, so it goes to the best free one, S03 (cos 0.6 >= 0.4)
    m = _map("[0.10][S01]a[2.90][45.00][S02]b[50.00]", bank)
    (r,) = m.fallback
    assert r["best"] == "S01" and r["best_occupied"] is True
    assert (r["assigned"], r["reason"]) == ("S03", "merged")
    # a second amplitude-1 voice: S01 is taken by the prefix and S03 by the first fallback merge,
    # the only free one (S02, cos 0) is below threshold -> new id
    m = _map("[0.10][S01]a[2.90][45.00][S02]b[50.00][55.00][S03]c[58.00]", bank)
    assert [(r["local"], r["assigned"], r["reason"]) for r in m.fallback] == [
        ("S02", "S03", "merged"),
        ("S03", None, "below_threshold"),
    ]
    assert m.local_to_global == {"S01": "S01", "S02": "S03", "S03": "S04"}


def test_m3b_fallback_occupied_everywhere_gives_new_id():
    bank = SpeakerBank(fake_embed, WAV_B, SR, threshold=0.4, min_speech_s=1.0)
    bank.update([seg(0, 5, "S01")], 0.0, 90.0)
    m = map_window(
        "[0.10][S01]a[2.90][45.00][S02]b[50.00]",
        exemplars=PLACED_1,
        prefix_len=PLEN_1,
        window_offset=90.0,
        next_global=2,
        resolve=lambda u, segs, occ: bank.resolve(u, segs, occ, 90.0, 180.0),
    )
    (r,) = m.fallback
    assert (r["assigned"], r["reason"], r["best_occupied"]) == (None, "all_occupied", True)
    assert m.local_to_global == {"S01": "S01", "S02": "S02"}


def test_m3b_bank_mean_is_duration_weighted_over_windows():
    wav = painted(200, [(0, 4, 1), (100, 103, 2)])
    bank = SpeakerBank(fake_embed, wav, SR, threshold=0.4, min_speech_s=1.0)
    bank.update([seg(0, 4, "S01")], 0.0, 90.0)
    bank.update([seg(100, 101, "S01"), seg(100.5, 103, "S02")], 90.0, 180.0)  # S01 clean only 0.5 s -> ignored
    assert bank.weight == {"S01": 4.0, "S02": pytest.approx(2.0)}
    bank.update([seg(100, 101, "S01")], 90.0, 180.0)
    v = np.array([4.0, 1.0, 0.0])
    np.testing.assert_allclose(bank.mean("S01"), v / np.linalg.norm(v))


def test_m3b_session_end_to_end_replay_and_convert():
    import json

    from vibevoice_asr.moss.convert import convert_row

    wav = painted(200, [(1, 6, 1), (7, 11, 2), (100, 104, 2), (120, 125, 3)])
    mem = SessionMemory(
        wav, SR, [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)], config=MemoryConfig.m3b(), embed=fake_embed
    )
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00][7.00][S02]b[11.00]")
    x1 = mem.next_input()
    # prefix: S01 [1, 6] 5 s + 2 s + S02 [7, 11] 4 s + 2 s = 13 s
    assert len(x1) == int(round((13 + 90) * SR))
    # model ignores exemplar 2 (empty) and names it S02 in the window at 100-104 s; S03 is a new voice
    w1 = mem.consume("[0.10][S01]p[4.90][23.00][S02]q[27.00][43.00][S03]r[48.00]")
    assert w1["map_counts"]["empty"] == 1
    assert w1["local_to_global"] == {"S01": "S01", "S02": "S02", "S03": "S03"}
    assert [(r["local"], r["reason"]) for r in w1["fallback"]] == [("S02", "merged"), ("S03", "all_occupied")]
    mem.next_input()
    mem.consume("[0.00][S01]z[1.00]")
    assert replay(mem.windows) == mem.segments
    row = {
        "id": "s",
        "mode": "m3b",
        "window_seconds": 90.0,
        "windows": mem.windows,
        "generate_s": 1.0,
        "duration": 200.0,
    }
    for w in row["windows"]:
        w.update(generated_tokens=1, truncated=False)
    out = convert_row(row)
    assert {s["Speaker"] for s in json.loads(out["raw_response"])} == {"S01", "S02", "S03"}
    row["windows"][1]["fallback"][0]["assigned"] = "S01"  # taken by the prefix mapping -> rejected
    with pytest.raises(ValueError):
        convert_row(row)


def test_m3b_requires_embedder():
    with pytest.raises(ValueError):
        SessionMemory(np.zeros(10, np.float32), SR, [(0.0, 0.1)], config=MemoryConfig.m3b())
