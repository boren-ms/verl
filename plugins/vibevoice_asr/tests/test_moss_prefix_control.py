"""P3-E0d prefix controls: silence (C) and foreign-speech (D) prefixes with the M3b layout."""

import json

import numpy as np
import pytest
from vibevoice_asr.moss.convert import convert_row
from vibevoice_asr.moss.memory import MemoryConfig, SessionMemory, build_prefix, replay_windows
from vibevoice_asr.moss.prefix_control import (
    ControlSession,
    build_session_plan,
    clean_pieces,
    group_key,
    window_layout,
)
from vibevoice_asr.moss.session_merge import m2_windows

SR = 100
CFG = MemoryConfig(gap_s=2.0, prefix_gap_s=2.0, short_fallback=False)  # M3b layout, no CAM++


def m3b_session():
    """A saved M3b-style session (3 windows; windows 1 and 2 have prefixes)."""
    wav = np.arange(200 * SR, dtype=np.float32)
    mem = SessionMemory(wav, SR, [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)], config=CFG)
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00][7.00][S02]b[11.00]", generated_tokens=1, truncated=False, input_s=90.0)
    x = mem.next_input()  # prefix 5 s + 2 s + 4 s + 2 s = 13 s
    mem.consume("[20.00][S01]c[25.00]", generated_tokens=1, truncated=False, input_s=len(x) / SR)
    x = mem.next_input()
    mem.consume("[30.00][S01]z[31.00]", generated_tokens=1, truncated=False, input_s=len(x) / SR)
    return wav, mem.windows


def test_layout_reproduces_m3b_prefix_exactly():
    wav, windows = m3b_session()
    assert [w["prefix_len"] for w in windows] == [0.0, 13.0, 20.0]  # window 2: S01, S02, S03
    lay = window_layout(windows[1], SR)
    assert lay["prefix_samples"] == 13 * SR
    assert [(s["start_sample"], s["n_samples"], s["m3b_speaker"]) for s in lay["slots"]] == [
        (0, 5 * SR, "S01"),
        (7 * SR, 4 * SR, "S02"),
    ]
    assert window_layout(windows[0], SR) == {"index": 0, "prefix_samples": 0, "slots": []}
    # same length as the prefix M3b built
    prefix, _, plen = build_prefix(wav, SR, [], gap_s=2.0, prefix_gap_s=2.0)
    assert plen == 0.0


def plan_for(windows, *, donor_audio="donor.wav"):
    pieces = {"me": {"A": [(0.0, 50.0)]}, "other": {"X": [(10.0, 20.0)], "Y": [(30.0, 45.0)], "Z": [(50.0, 58.0)]}}
    return build_session_plan(
        "me",
        windows,
        dataset="davidai-test",
        sessions=["me", "other"],
        pieces=pieces,
        audio={"me": "me.wav", "other": donor_audio},
        sr=SR,
        seed=1,
    )


def test_silence_prefix_is_zeros_of_the_same_length_and_output_maps_like_m3b():
    wav, windows = m3b_session()
    plan = plan_for(windows)
    cs = ControlSession(wav, SR, [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)], plan, "m3b-silence")
    x0 = cs.next_input()
    assert np.array_equal(x0, wav[: 90 * SR])
    cs.consume("[1.00][S01]a[6.00]", generated_tokens=1, truncated=False)
    x1 = cs.next_input()
    assert len(x1) == (13 + 90) * SR
    assert not x1[: 13 * SR].any() and np.array_equal(x1[13 * SR :], wav[90 * SR : 180 * SR])
    # a segment inside the prefix is dropped, a straddling one is clipped, times become absolute
    rec = cs.consume("[1.00][S01]p[4.00][12.00][S02]q[15.00][20.00][S01]c[25.00]", generated_tokens=1, truncated=False)
    assert rec["exemplars"] == [] and rec["prefix_len"] == 13.0 and rec["control"]["mode"] == "m3b-silence"
    assert rec["map_counts"]["dropped_prefix_segments"] == 1 and rec["map_counts"]["clipped_straddle"] == 1
    cs.next_input()
    cs.consume("", generated_tokens=0, truncated=False)
    row = {
        "id": "me",
        "mode": "m3b-silence",
        "window_seconds": 90.0,
        "windows": cs.windows,
        "generate_s": 0,
        "duration": 200,
    }
    replay_windows(row["windows"])  # online labels reproduce
    idx, lo, hi, segs = m2_windows(row["windows"])[1]
    assert [(s.start, s.end, s.speaker) for s in segs] == [(90.0, 92.0, "w001_S02"), (97.0, 102.0, "w001_S01")]
    out = json.loads(convert_row(row, {"w000_S01": "spk00", "w001_S01": "spk00", "w001_S02": "spk01"})["raw_response"])
    assert [(s["Start"], s["Speaker"]) for s in out] == [(1.0, "spk00"), (90.0, "spk01"), (97.0, "spk00")]


def test_foreign_prefix_puts_donor_clips_in_the_slots():
    wav, windows = m3b_session()
    plan = plan_for(windows)
    donor = -np.arange(60 * SR, dtype=np.float32) - 1
    cs = ControlSession(
        wav, SR, [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)], plan, "m3b-foreign", load_donor=lambda p: donor
    )
    cs.next_input()
    cs.consume("", generated_tokens=0, truncated=False)
    x1 = cs.next_input()
    slots = plan["windows"][1]["slots"]
    for s in slots:
        clip = x1[s["start_sample"] : s["start_sample"] + s["n_samples"]]
        assert np.array_equal(clip, donor[s["src_start_sample"] : s["src_start_sample"] + s["n_samples"]])
    assert not x1[5 * SR : 7 * SR].any() and not x1[11 * SR : 13 * SR].any()  # gaps and tail stay silent
    # one donor speaker per M3b id, distinct in a window, consistent across windows, inside a clean piece
    assert sorted(plan["assign"]) == ["S01", "S02", "S03"]
    assert sorted(s for _, s in plan["assign"].values()) == ["X", "Y", "Z"]
    piece = {"X": (10.0, 20.0), "Y": (30.0, 45.0), "Z": (50.0, 58.0)}
    for w in plan["windows"]:
        for s in w["slots"]:
            a, b = piece[s["src_speaker"]]
            assert a <= s["src_start"] and s["src_end"] <= b + 1e-9
            assert s["src_speaker"] == plan["assign"][s["m3b_speaker"]][1]
    assert plan_for(windows) == plan  # deterministic


def test_donor_pool_skips_same_group_and_too_short_speakers():
    _, windows = m3b_session()
    pieces = {
        "ES2004a": {"A": [(0.0, 50.0)]},
        "ES2004b": {"A": [(0.0, 50.0)]},  # same series: never a donor
        "IS1009a": {"P": [(0.0, 3.0)], "Q": [(0.0, 9.0)], "R": [(20.0, 30.0)], "S": [(40.0, 46.0)]},  # P < 5 s
    }
    plan = build_session_plan(
        "ES2004a",
        windows,
        dataset="ami-sdm",
        sessions=sorted(pieces),
        pieces=pieces,
        audio={k: k for k in pieces},
        sr=SR,
        seed=3,
    )
    used = {d for d, _ in plan["assign"].values()}
    assert used == {"IS1009a"}
    assert sorted(s for _, s in plan["assign"].values()) == ["Q", "R", "S"]
    assert plan["skipped_donor_speakers"] in ([], [["IS1009a", "P"]])
    assert group_key("ami-ihm", "ES2004b") == "ES2004"
    assert group_key("alimeeting-test", "R8009_M8021") == "R8009"
    assert group_key("aishell4-test", "L_R003S02C02") == "L_R003"


def test_clean_pieces_bridges_short_own_pauses_but_not_other_speakers():
    p = clean_pieces({"A": [(0.0, 1.0), (1.3, 2.0), (3.0, 4.0), (4.2, 5.0)], "B": [(4.05, 4.15)]})
    assert p["A"] == [(0.0, 2.0), (3.0, 4.05), (4.15, 5.0)]
    assert p["B"] == [(4.05, 4.15)]


def test_layout_rejects_wrong_prefix_len():
    _, windows = m3b_session()
    bad = {**windows[1], "prefix_len": 12.0}
    with pytest.raises(ValueError):
        window_layout(bad, SR)
