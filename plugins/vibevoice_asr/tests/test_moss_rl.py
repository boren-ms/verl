"""P3 v3 linked RL: trajectory state, rewards (incl. CAM++ linking), prefix/time mapping.

PYTHONPATH=plugins/vibevoice_asr/src python -m pytest -q plugins/vibevoice_asr/tests/test_moss_rl.py
"""

import glob
import json
import random
from pathlib import Path

import numpy as np
import pytest

from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.memory import (
    MemoryConfig,
    SessionMemory,
    build_prefix,
    clip_to_window,
    map_window,
    replay_windows,
    select_exemplars,
)
from vibevoice_asr.moss.rl_prep import merge_turns, split_session
from vibevoice_asr.moss.rl_score import (
    WindowOutput,
    combine,
    cpwer_counts,
    der_counts,
    levenshtein,
    score_span,
    tokens,
    trajectory_reward,
)
from vibevoice_asr.moss.rl_traj import FileWav, compact_history, restore, snapshot

SR = 16000


def rand_segments(rng, n, lo, hi, speakers):
    out = []
    for _ in range(n):
        a = rng.uniform(lo, hi - 0.5)
        out.append((round(a, 2), round(min(hi, a + rng.uniform(0.3, 8)), 2), rng.choice(speakers)))
    return out


# ------------------------------------------------------------------ text / cpWER


def test_tokens_mixed_language():
    assert tokens("Hello, World! it's") == ["hello", "world", "it's"]
    assert tokens("你好，世界。OK 3D") == ["你", "好", "世", "界", "ok", "3d"]
    assert tokens("<sil> [laughter]") == ["sil", "laughter"]  # references are tag-stripped in rl_prep


def test_levenshtein_matches_dp():
    def dp(a, b):
        d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            p, d[0] = d[:], i
            for j in range(1, len(b) + 1):
                d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (a[i - 1] != b[j - 1]))
        return d[-1]

    rng = random.Random(0)
    for _ in range(300):
        a = [rng.choice("abc") for _ in range(rng.randint(0, 15))]
        b = [rng.choice("abcd") for _ in range(rng.randint(0, 15))]
        assert levenshtein(a, b) == dp(a, b)


def test_cpwer_matches_meeteval():
    meeteval = pytest.importorskip("meeteval")
    rng = random.Random(1)
    vocab = "a b c d e f".split()
    for t in range(40):
        ref = {f"r{i}": [rng.choice(vocab) for _ in range(rng.randint(0, 12))] for i in range(rng.randint(1, 4))}
        hyp = {f"h{i}": [rng.choice(vocab) for _ in range(rng.randint(0, 12))] for i in range(rng.randint(1, 5))}
        if not sum(map(len, ref.values())):
            continue
        ours = cpwer_counts(ref, hyp)
        r = meeteval.io.SegLST(
            [{"session_id": "s", "speaker": k, "words": " ".join(v), "start_time": 0, "end_time": 1} for k, v in ref.items()]
        )
        h = meeteval.io.SegLST(
            [{"session_id": "s", "speaker": k, "words": " ".join(v), "start_time": 0, "end_time": 1} for k, v in hyp.items()]
        )
        er = meeteval.wer.cpwer(r, h)["s"]
        assert ours["errors"] == er.errors and ours["length"] == er.length, t


# ------------------------------------------------------------------ DER


def test_der_perfect_and_permutation():
    ref = [(0, 10, "A"), (12, 20, "B")]
    hyp = [(0, 10, "x"), (12, 20, "y")]
    d = der_counts(ref, hyp, 0, 30)
    assert d["der"] == 0 and d["n_ref_spk"] == d["n_hyp_spk"] == 2


def test_der_collar_and_overlap_exclusion():
    ref = [(0, 10, "A"), (5, 15, "B")]  # 5-10 overlap is excluded
    d = der_counts(ref, [], 0, 20)
    # scored: [0.25,4.75] and [10.25,14.75] (collars at 0,5,10,15)
    assert d["ref"] == pytest.approx(9.0, abs=0.02)
    assert d["miss"] == pytest.approx(9.0, abs=0.02) and d["der"] == pytest.approx(1.0)


def test_der_matches_md_eval():
    meeteval = pytest.importorskip("meeteval")
    import shutil

    if not shutil.which("perl"):
        pytest.skip("md-eval needs perl")
    rng = random.Random(2)
    for t in range(40):
        # md-eval expects one speaker turn at a time per speaker: merge same-speaker overlaps first
        ref = merge_turns([(*x, "") for x in rand_segments(rng, 12, 0, 60, ["A", "B", "C"])], 0.0)
        hyp = merge_turns([(*x, "") for x in rand_segments(rng, 12, 0, 60, ["x", "y", "z", "w"])], 0.0)
        r = meeteval.io.RTTM.parse(
            "".join(f"SPEAKER s 1 {a:.2f} {b - a:.2f} <NA> <NA> {k} <NA> <NA>\n" for a, b, k in ref)
        )
        h = meeteval.io.RTTM.parse(
            "".join(f"SPEAKER s 1 {a:.2f} {b - a:.2f} <NA> <NA> {k} <NA> <NA>\n" for a, b, k in hyp)
        )
        uem = meeteval.io.UEM.parse("s 1 0.00 60.00\n")
        md = meeteval.der.md_eval_22(r, h, collar=0.25, regions="nooverlap", uem=uem)["s"]
        ours = der_counts(ref, hyp, 0, 60)
        assert ours["ref"] == pytest.approx(float(md.scored_speaker_time), abs=0.2), t
        assert ours["der"] == pytest.approx(float(md.error_rate), abs=0.005), t


# ------------------------------------------------------------------ trajectory state


def random_history(rng, n_windows=4):
    hist = []
    for w in range(n_windows):
        lo, hi = 90.0 * w, 90.0 * (w + 1)
        segs = [Segment(a, b, s, "") for a, b, s in rand_segments(rng, 10, lo, hi, ["S01", "S02", "S03", "S04", "S05"])]
        hist.extend(clip_to_window(segs, lo, hi))
    return hist


def test_compact_history_reproduces_exemplar_choice():
    rng = random.Random(3)
    for t in range(200):
        hist = random_history(rng, rng.randint(1, 5))
        own = [
            Segment(a, b, s, "")
            for a, b, s in rand_segments(rng, rng.randint(0, 8), 500, 590, ["S01", "S03", "S06", "S07"])
        ]
        own = clip_to_window(own, 500, 590)
        compact = [Segment(a, b, s, "") for a, b, s in compact_history(hist)]
        for max_speakers in (8, 3):
            want, _ = select_exemplars(hist + own, max_speakers=max_speakers, short_fallback=False)
            got, _ = select_exemplars(compact + own, max_speakers=max_speakers, short_fallback=False)
            assert want == got, t


class FakeEmbed:
    """Deterministic 'speaker embedding' = mean of a per-sample signature (tests only)."""

    def __call__(self, wav):
        v = np.array([np.mean(wav), np.std(wav), 1.0])
        return v / np.linalg.norm(v)


def test_restore_continues_like_full_session():
    rng = random.Random(4)
    wav = rng.random() + np.random.default_rng(4).standard_normal(SR * 400).astype(np.float32) * 0.1
    plan = [(90.0 * i, 90.0) for i in range(4)] + [(360.0, 40.0)]
    raws = []
    for i, (o, n) in enumerate(plan):
        # raw outputs relative to the window input (prefix included); generated after the prefix is known
        raws.append(i)
    full = SessionMemory(wav, SR, plan, config=MemoryConfig.m3b(), embed=FakeEmbed())
    texts = {}

    def fake_raw(mem, k, rng):
        p = mem._pending
        segs = []
        t = p["prefix_len"] + 0.5
        for e_i, e in enumerate(p["exemplars"]):  # transcribe exemplars as local speakers in order
            segs.append(f"[{e.pos_start:.2f}][S{e_i + 1:02d}]x[{e.pos_end:.2f}]")
        while t < p["prefix_len"] + p["length"] - 3:
            d = rng.uniform(1, 9)
            segs.append(f"[{t:.2f}][S{rng.randint(1, 4):02d}]hello world[{min(t + d, p['prefix_len'] + p['length']):.2f}]")
            t += d + rng.uniform(0, 1)
        return "".join(segs)

    states = []
    for k in range(len(plan)):
        states.append(snapshot(full))
        full.next_input()
        texts[k] = fake_raw(full, k, random.Random(k))
        full.consume(texts[k])
    for start in (1, 2):
        mem = restore(json.loads(json.dumps(states[start])), wav, SR, plan[start:], FakeEmbed())
        for j, k in enumerate(range(start, len(plan))):
            a = mem.next_input()
            want = full.windows[k]
            assert abs(len(a) / SR - (want["prefix_len"] + want["length"])) < 1e-3
            rec = mem.consume(texts[k])
            assert rec["exemplars"] == want["exemplars"] and rec["prefix_len"] == want["prefix_len"]
            assert rec["local_to_global"] == want["local_to_global"]


def test_file_wav_slices(tmp_path):
    import soundfile as sf

    x = (np.arange(SR * 5) % 1000 / 1000).astype(np.float32)
    sf.write(tmp_path / "a.wav", x, SR, subtype="FLOAT")
    w = FileWav(str(tmp_path / "a.wav"), SR, span=(2.0, 4.0))
    np.testing.assert_allclose(w[SR * 2 : SR * 3], x[SR * 2 : SR * 3])
    np.testing.assert_allclose(w[100:500], x[100:500])  # outside the span: read from disk


def test_prefix_time_conversion():
    """Kept segments: t - prefix_len + window_offset; prefix-midpoint segments dropped; straddlers clipped."""
    wav = np.zeros(SR * 200, np.float32)
    from vibevoice_asr.moss.memory import Exemplar

    _, placed, prefix_len = build_prefix(wav, SR, [Exemplar("S01", 10, 14), Exemplar("S02", 20, 24)], gap_s=2, prefix_gap_s=2)
    assert prefix_len == pytest.approx(4 + 2 + 4 + 2)
    raw = "[0.00][S01]a[4.00][6.00][S02]b[10.00][11.00][S02]c[14.00][20.00][S03]d[25.00]"
    m = map_window(raw, exemplars=placed, prefix_len=prefix_len, window_offset=180.0, next_global=3)
    assert [(s.start, s.end, s.speaker) for s in m.segments] == [(180.0, 182.0, "S02"), (188.0, 193.0, "S03")]
    assert m.counts["clipped_straddle"] == 1 and m.counts["dropped_prefix_segments"] == 2


# ------------------------------------------------------------------ rewards


def test_window_and_linked_reward_perfect():
    ref_segs = [(0, 30, "A"), (40, 80, "B"), (95, 150, "A"), (160, 175, "C")]
    ref_words = [(a, b, s, "hello world " * 3) for a, b, s in ref_segs]
    # local labels differ per window; window 1 calls A "S02"
    w0 = WindowOutput(0, 0, 90, [Segment(0, 30, "S01", "hello world " * 3), Segment(40, 80, "S02", "hello world " * 3)])
    w1 = WindowOutput(1, 90, 180, [Segment(95, 150, "S02", "hello world " * 3), Segment(160, 175, "S01", "hello world " * 3)])
    sig = {"A": 0.0, "B": 1.0, "C": 2.0}
    wav = np.zeros(SR * 180, np.float32)
    for a, b, s in ref_segs:
        wav[int(a * SR) : int(b * SR)] = sig[s]

    def embed(x):
        v = np.zeros(3)
        v[int(round(float(np.median(x))))] = 1
        return v

    r = trajectory_reward([w0, w1], ref_segs, ref_words, mode="main", wav_slice=lambda a, b: wav[int(a * SR) : int(b * SR)], embed=embed)
    assert r["r_win"] == pytest.approx(1.0) and r["r_linked"] == pytest.approx(1.0)
    assert r["score"] == pytest.approx(1.5) and r["lnk_spk_err"] == 0
    rw = trajectory_reward([w0, w1], ref_segs, ref_words, mode="win", wav_slice=lambda a, b: wav[int(a * SR) : int(b * SR)], embed=embed)
    assert rw["score"] == pytest.approx(1.0)
    # wrong linking (no linking possible: every speaker gets its own cluster) hurts only R_linked
    bad = trajectory_reward(
        [w0, w1], ref_segs, ref_words, mode="main", wav_slice=lambda a, b: wav[int(a * SR) : int(b * SR)],
        embed=lambda x: np.random.default_rng(int(1e3 * float(np.median(x)) + len(x))).standard_normal(3),
        threshold=2.0,
    )
    assert bad["r_win"] == pytest.approx(1.0) and bad["r_linked"] < 1.0 and bad["lnk_spk_err"] > 0
    # invalid window -> 0
    w1i = WindowOutput(1, 90, 180, w1.segments, valid=False)
    inv = trajectory_reward([w0, w1i], ref_segs, ref_words, mode="win")
    assert inv["score"] == 0 and inv["invalid"] == 1 and inv["r_win"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        trajectory_reward([w0, w1], ref_segs, ref_words, mode="main")


def test_score_span_formula_and_empty_reference():
    s = score_span([(0, 10, "A")], [(0, 10, "A", "a b c d")], [Segment(0, 10, "x", "a b")], 0, 20)
    assert s["cpwer"] == pytest.approx(0.5) and s["der"] == pytest.approx(0)
    assert s["score"] == pytest.approx(combine(0, 0.5)) == pytest.approx(0.75)
    e = score_span([], [], [Segment(0, 5, "x", "hi")], 0, 20)
    assert e["der"] == 1 and e["cpwer"] == 1 and e["score"] == 0
    q = score_span([], [], [], 0, 20)
    assert q["score"] == 1


def test_window_validity():
    from vibevoice_asr.moss.rl_traj import window_validity

    assert window_validity("[0.00][S01]hi[1.00]", truncated=False, input_s=90)[0]
    assert window_validity("", truncated=False, input_s=90)[0]
    assert window_validity("[0.00][S01]hi[1.00]", truncated=True, input_s=90) == (False, "truncated")
    assert window_validity("garbage text", truncated=False, input_s=90) == (False, "unparsed")
    assert window_validity("[0.00][S01]hi[500.00]", truncated=False, input_s=90) == (False, "bad_time")


# ------------------------------------------------------------------ data


def test_split_session_tiles_in_order():
    rng = random.Random(0)
    for n in range(0, 40):
        groups = split_session(n, [2, 3, 4], rng)
        covered = [i for s, k in groups for i in range(s, s + k)]
        assert covered == list(range(len(covered))) and n - len(covered) < 2
        assert all(k in (2, 3, 4) for _, k in groups)


def test_merge_turns():
    words = [(0, 1, "A", "x"), (1.5, 2, "A", "y"), (3.5, 4, "A", "z"), (0.5, 0.8, "B", "w")]
    assert merge_turns(words, 1.0) == [(0, 2, "A"), (0.5, 0.8, "B"), (3.5, 4, "A")]


M3B = "/home/boren/data/mwin/results/mwin-moss-m3b-vllm-20261210-r1/ami-ihm/w*/details.raw.jsonl"


def test_replayed_session_window_windows_are_local_and_absolute():
    """On a real saved M3b session: the trajectory local outputs (agent helper) equal memory.local_segments."""
    paths = sorted(glob.glob(M3B))
    if not paths:
        pytest.skip("no local M3b decode")
    from vibevoice_asr.moss.memory import local_segments
    from vibevoice_asr.moss.rl_traj import local_window_segments

    row = json.loads(Path(paths[0]).read_text().splitlines()[0])
    ms = replay_windows(row["windows"])

    class M:
        segments = []

    for w, m in zip(sorted(row["windows"], key=lambda w: w["index"]), ms, strict=True):
        M.segments = list(m.segments)
        got = local_window_segments(M, 0, {"local_to_global": m.local_to_global})
        assert got == local_segments(m)
        assert all(w["offset"] - 1e-6 <= s.start for s in got)
