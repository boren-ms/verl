import numpy as np
import pytest
from vibevoice_asr.moss.format import merge_windows, window_plan, window_plan_overlap, window_segments
from vibevoice_asr.moss.loop_guard import GuardConfig, guard_windows, reasons, stall_chars
from vibevoice_asr.moss.speaker_link import speaker_intervals


@pytest.mark.parametrize("duration", [100.0, 600.0, 899.0, 1200.0, 1500.0, 2187.3])
def test_zero_overlap_matches_window_plan(duration):
    plan, keep = window_plan_overlap(duration, 600.0, 0.0, 300.0)
    assert plan == window_plan(duration, 600.0, 300.0)
    assert keep[0][0] == 0.0 and keep[-1][1] == pytest.approx(duration)
    for (off, length), (lo, hi) in zip(plan, keep, strict=True):
        assert (lo, hi) == pytest.approx((off, off + length))


def test_overlap_plan_exact():
    plan, keep = window_plan_overlap(1700.0, 600.0, 30.0, 300.0)
    # windows start at 0, 570, 1140; the third ends at 1700 and adds 530 s beyond 1170 -> kept
    assert plan == [(0.0, 600.0), (570.0, 600.0), (1140.0, 560.0)]
    assert keep == [(0.0, 585.0), (585.0, 1155.0), (1155.0, 1700.0)]
    plan, keep = window_plan_overlap(1300.0, 600.0, 30.0, 300.0)
    # third window 1140-1300 adds 130 s < 300 -> merged into the second
    assert plan == [(0.0, 600.0), (570.0, 730.0)]
    assert keep == [(0.0, 585.0), (585.0, 1300.0)]
    with pytest.raises(ValueError):
        window_plan_overlap(1000.0, 600.0, 600.0)


def test_keep_range_stitches_by_midpoint():
    w0 = {
        "index": 0,
        "offset": 0.0,
        "length": 600.0,
        "keep": [0.0, 585.0],
        "raw": "[570.0][S01] a[580.0][580.0][S02] b[595.0]",
    }
    w1 = {
        "index": 1,
        "offset": 570.0,
        "length": 600.0,
        "keep": [585.0, 1170.0],
        "raw": "[0.5][S01] a2[10.0][10.0][S03] b2[25.0]",
    }
    assert [s.text for s in window_segments(w0)] == ["a"]  # midpoint 587.5 of "b" belongs to w1
    assert [s.text for s in window_segments(w1)] == ["b2"]  # midpoint 575.25 of "a2" belongs to w0
    merged = merge_windows([w1, w0])
    assert [(s.speaker, s.text) for s in merged] == [("w000_S01", "a"), ("w001_S03", "b2")]
    intervals = speaker_intervals([w0, w1])
    assert set(intervals) == {"w000_S01", "w001_S03"}
    assert intervals["w001_S03"] == (1, [(585.0, 595.0)])  # clipped to the keep range


def test_no_keep_is_unchanged():
    w = {"index": 2, "offset": 100.0, "length": 50.0, "raw": "[1.0][S01] x[2.0]"}
    assert [(s.start, s.speaker) for s in window_segments(w)] == [(101.0, "w002_S01")]


def test_stall_and_reasons():
    assert stall_chars("") == 0
    raw = "[0.0][S01] hello[1.0]" + "[1.0][S01] " + "x" * 50
    assert stall_chars(raw) == len(raw) - raw.index("[1.0]") - len("[1.0]")
    cfg = GuardConfig(max_tokens_per_s=10.0, stall_chars=40)
    ok = {"raw": "[0.0][S01] hi[1.0]", "generated_tokens": 10, "length": 10.0, "finish_reason": "stop"}
    assert reasons(ok, cfg) == []
    assert reasons({**ok, "generated_tokens": 101}, cfg) == ["overlong"]
    assert reasons({**ok, "finish_reason": "length"}, cfg) == ["length"]
    loop = "[0.0][S01] " + "N O G I " * 40
    assert set(reasons({**ok, "raw": loop}, cfg)) == {"ngram", "stall"}


def test_guard_splits_and_recurses():
    sr = 10
    wav = np.zeros(1200 * sr, np.float32)
    bad = "[0.0][S01] " + "N O G I " * 40
    calls = []

    def generate(prompt, audios, rate):
        calls.append([len(a) / rate for a in audios])
        # first-level halves: the first half still loops, the second is fine
        out = []
        for a in audios:
            looping = len(calls) == 1 and len(out) == 0
            out.append(
                {
                    "raw": bad if looping else "[1.0][S01] ok[2.0]",
                    "prompt_len": 1,
                    "generated_tokens": 5,
                    "finish_reason": "stop",
                }
            )
        return out

    windows = [
        {
            "index": 0,
            "offset": 0.0,
            "length": 600.0,
            "raw": bad,
            "generated_tokens": 5,
            "finish_reason": "stop",
            "keep": [0.0, 585.0],
        },
        {
            "index": 1,
            "offset": 570.0,
            "length": 630.0,
            "raw": "[1.0][S01] ok[2.0]",
            "generated_tokens": 5,
            "finish_reason": "stop",
            "keep": [585.0, 1200.0],
        },
    ]
    cfg = GuardConfig(min_seconds=100.0, max_depth=2)
    out, record = guard_windows(windows, wav, sr, generate, prompt_text="p", max_new_tokens=100, config=cfg)
    assert calls == [[300.0, 300.0], [150.0, 150.0]]
    assert [(w["offset"], w["length"], w.get("keep")) for w in out] == [
        (0.0, 150.0, (0.0, 150.0)),
        (150.0, 150.0, (150.0, 300.0)),
        (300.0, 300.0, (300.0, 585.0)),
        (570.0, 630.0, [585.0, 1200.0]),
    ]
    assert len({w["index"] for w in out}) == 4
    assert [r["index"] for r in record["replaced"]] == [0, 2]
    assert record["replaced"][0]["loop_reasons"]


def test_guard_stops_at_min_seconds():
    sr = 10
    bad = "[0.0][S01] " + "N O G I " * 40
    windows = [{"index": 0, "offset": 0.0, "length": 100.0, "raw": bad, "generated_tokens": 5, "finish_reason": "stop"}]

    def generate(*_):
        raise AssertionError("must not decode")

    out, record = guard_windows(
        windows,
        np.zeros(1000, np.float32),
        sr,
        generate,
        prompt_text="p",
        max_new_tokens=100,
        config=GuardConfig(min_seconds=60.0),
    )
    assert out[0]["loop_reasons"] and record["replaced"] == []


def test_fill_gaps_merges_same_speaker_only():
    from vibevoice_asr.moss.format import Segment, fill_gaps

    segs = [
        Segment(0.0, 1.0, "A", "a"),
        Segment(1.4, 2.0, "A", "b"),
        Segment(1.5, 1.8, "B", "x"),
        Segment(3.0, 4.0, "A", "c"),
        Segment(4.2, 5.0, "B", "y"),
    ]
    assert fill_gaps(segs, 0.0) == segs
    assert fill_gaps(segs, 0.5) == [
        Segment(0.0, 2.0, "A", "a b"),
        Segment(1.5, 1.8, "B", "x"),
        Segment(3.0, 4.0, "A", "c"),
        Segment(4.2, 5.0, "B", "y"),
    ]
    assert fill_gaps(segs, 1.01)[0] == Segment(0.0, 4.0, "A", "a b c")


def test_convert_counts_loop_guard_tokens():
    from vibevoice_asr.moss.convert import convert_row

    row = {
        "id": "s",
        "window_seconds": 600.0,
        "mode": "m1",
        "duration": 600.0,
        "generate_s": 1.0,
        "windows": [
            {
                "index": 1,
                "offset": 0.0,
                "length": 300.0,
                "raw": "[1.0][S01] a[2.0]",
                "generated_tokens": 7,
                "truncated": False,
                "parent_index": 0,
            },
            {
                "index": 2,
                "offset": 300.0,
                "length": 300.0,
                "raw": "[1.0][S01] b[2.0]",
                "generated_tokens": 5,
                "truncated": False,
                "parent_index": 0,
            },
        ],
        "loop_guard": {"replaced": [{"index": 0, "generated_tokens": 100}]},
    }
    out = convert_row(row, {"w001_S01": "spk00", "w002_S01": "spk00"})
    assert out["generated_tokens"] == 112 and out["n_windows"] == 2
