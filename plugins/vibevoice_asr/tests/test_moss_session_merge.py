"""M3c (session-level CAM++ merge of M3b global ids) and the M2-on-M3b control."""

import json

import numpy as np
import pytest
from vibevoice_asr.moss.convert import convert_row
from vibevoice_asr.moss.memory import SessionMemory
from vibevoice_asr.moss.session_merge import (
    global_embeddings,
    m2_windows,
    m3c_units,
    merge_globals,
)
from vibevoice_asr.moss.speaker_link import constrained_ahc, constrained_ahc_sets

E1, E2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


def unit(g, seconds, window=0):
    return {"window": window, "global": g, "seconds": seconds}


# ---------------- cannot-link ----------------


def test_cannot_link_blocks_ids_sharing_a_window():
    gemb = {"S01": E1, "S02": E1, "S03": E1}
    occurs = {"S01": {0}, "S02": {0}, "S03": {1}}  # S01 and S02 co-occur in window 0
    mapping, log = merge_globals(gemb, occurs, 0.4)
    assert mapping == {"S01": "S01", "S02": "S02", "S03": "S01"}
    assert len(log) == 1 and log[0]["a"] == ["S01"] and log[0]["b"] == ["S03"]


def test_cannot_link_is_checked_between_whole_clusters():
    # S01~S02~S03 identical; S03 shares window 5 with S01 only. Once S01+S02 merge, S03 must not join.
    gemb = {"S01": E1, "S02": E1, "S03": E1}
    occurs = {"S01": {0, 5}, "S02": {1}, "S03": {5, 6}}
    mapping, _ = merge_globals(gemb, occurs, 0.4)
    assert mapping == {"S01": "S01", "S02": "S01", "S03": "S03"}


def test_constrained_ahc_sets_matches_single_group_version():
    rng = np.random.default_rng(0)
    e = rng.standard_normal((7, 4))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    groups = [0, 0, 1, 1, 2, 3, 3]
    assert constrained_ahc(e @ e.T, groups, 0.0) == constrained_ahc_sets(e @ e.T, [{g} for g in groups], 0.0)[0]


def test_threshold_and_merge_only():
    gemb = {"S01": E1, "S02": E2, "S03": (E1 + E2) / np.sqrt(2)}  # cos(S01,S03) = 0.707
    occurs = {"S01": {0}, "S02": {1}, "S03": {2}}
    assert merge_globals(gemb, occurs, 0.8)[0] == {g: g for g in occurs}
    mapping, log = merge_globals(gemb, occurs, 0.4)
    # S03 joins S01 (tie with S02 broken by order); average link to S02 is then 0.35 < 0.4
    assert mapping == {"S01": "S01", "S02": "S02", "S03": "S01"}
    assert [r["sim"] for r in log] == [pytest.approx(0.7071, abs=1e-4)]


# ---------------- duration-weighted mean ----------------


def test_global_embedding_is_duration_weighted_mean_of_units():
    units = [unit("S01", 3.0, 0), unit("S01", 1.0, 1), unit("S02", 2.0, 0), unit("S01", 0.5, 2)]
    embs = [E1, E2, E2, None]  # the 0.5 s unit has no embedding and no weight
    g = global_embeddings(units, embs)
    v = 3 * E1 + 1 * E2
    np.testing.assert_allclose(g["S01"], v / np.linalg.norm(v))
    np.testing.assert_allclose(g["S02"], E2)


def test_weighting_decides_the_merge():
    # S01 = 3 s of E1 + 1 s of E2 -> cos with E2 is 0.32 (unweighted mean would give 0.71)
    units = [unit("S01", 3.0, 0), unit("S01", 1.0, 1), unit("S02", 2.0, 2)]
    gemb = global_embeddings(units, [E1, E2, E2])
    assert merge_globals(gemb, {"S01": {0, 1}, "S02": {2}}, 0.4)[0] == {"S01": "S01", "S02": "S02"}


# ---------------- ids without an embedding keep their label ----------------


def test_ids_without_embedding_are_untouched():
    units = [unit("S01", 4.0, 0), unit("S02", 0.6, 1), unit("S03", 2.0, 2)]
    gemb = global_embeddings(units, [E1, None, E1])
    assert set(gemb) == {"S01", "S03"}
    mapping, _ = merge_globals(gemb, {"S01": {0}, "S02": {1}, "S03": {2}}, 0.4)
    assert mapping == {"S01": "S01", "S02": "S02", "S03": "S01"}
    # nothing embedded at all -> identity
    assert merge_globals({}, {"S01": {0}, "S02": {1}}, 0.4)[0] == {"S01": "S01", "S02": "S02"}


# ---------------- units, M2-on-M3b windows and convert on a real session ----------------

SR = 100


def session_row():
    wav = np.zeros(200 * SR, np.float32)
    mem = SessionMemory(wav, SR, [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)])
    mem.next_input()
    mem.consume("[1.00][S01]a[6.00][7.00][S02]b[11.00][11.50][S02]o[12.00]", generated_tokens=1, truncated=False)
    mem.next_input()  # prefix: 5 s + 0.5 s + 4 s + 1 s = 10.5 s
    # no local speaker covers an exemplar -> new globals S03 (5 s) and S04 (0.4 s, inside S03)
    mem.consume("[20.50][S01]c[25.50][25.00][S02]d[25.40]", generated_tokens=1, truncated=False)
    mem.next_input()
    # prefix: S01 5 s, S02 4 s, S03 4.5 s (S04 has only 0.4 s) -> 15.5 s; "z" -> new S05
    mem.consume("[30.00][S01]z[31.00]", generated_tokens=1, truncated=False)
    return {
        "id": "s",
        "mode": "m3b",
        "window_seconds": 90.0,
        "windows": mem.windows,
        "generate_s": 1.0,
        "duration": 200.0,
    }


def test_m3c_units_and_cooccurrence_from_replayed_windows():
    row = session_row()
    units, occurs = m3c_units(row["windows"])
    w1 = row["windows"][1]
    assert w1["local_to_global"] == {"S01": "S03", "S02": "S04"}
    got = {(u["window"], u["global"]): round(u["seconds"], 3) for u in units}
    # window 0: S01 [1, 6]; S02 [7, 11] + [11.5, 12]
    # window 1: S03 at [100, 105] minus S04 [104.5, 104.9] -> 4.6 s
    assert got[(0, "S01")] == 5.0 and got[(0, "S02")] == pytest.approx(4.5)
    assert got[(1, "S03")] == pytest.approx(4.6) and got[(1, "S04")] == 0.0
    assert occurs == {"S01": {0}, "S02": {0}, "S03": {1}, "S04": {1}, "S05": {2}}


def test_m2_windows_use_local_labels_without_prefix():
    wins = m2_windows(session_row()["windows"])
    idx, lo, hi, segs = wins[1]
    assert (idx, lo, hi) == (1, 90.0, 180.0)
    assert [(s.start, s.end, s.speaker) for s in segs] == [(100.0, 105.0, "w001_S01"), (104.5, 104.9, "w001_S02")]


def test_convert_applies_global_and_local_maps_to_m3b_rows():
    row = session_row()
    plain = json.loads(convert_row(row)["raw_response"])
    m3c = json.loads(
        convert_row(row, {"S01": "S01", "S02": "S02", "S03": "S01", "S04": "S04", "S05": "S05"})["raw_response"]
    )
    assert [s["Speaker"] for s in plain] == ["S01", "S02", "S02", "S03", "S04", "S05"]
    assert [s["Speaker"] for s in m3c] == ["S01", "S02", "S02", "S01", "S04", "S05"]
    assert [(s["Start"], s["End"]) for s in plain] == [(s["Start"], s["End"]) for s in m3c]
    local = {"w000_S01": "spk00", "w000_S02": "spk01", "w001_S01": "spk00", "w001_S02": "spk02", "w002_S01": "spk01"}
    m2 = json.loads(convert_row(row, local)["raw_response"])
    assert [s["Speaker"] for s in m2] == ["spk00", "spk01", "spk01", "spk00", "spk02", "spk01"]
    with pytest.raises(KeyError):
        convert_row(row, {"S01": "S01"})
