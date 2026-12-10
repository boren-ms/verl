"""Long-form diagnostics: resegmented manifests, seam dedup, overlap merge, bins."""

import numpy as np
import pytest

from recipe.phimm.tools.longform_merge import (
    bin_of,
    cut_distance,
    entity_vocabulary,
    error_events,
    hyp_to_ref_map,
    lcs_pairs,
    overlap_merge,
    paired_bootstrap,
    seam_dedup,
    word_class,
)
from recipe.phimm.tools.openlong_resegment import merge_parent, overlap_parent, split_selector, transform

MEMBER = "az://x/audio.zip!68:1000"


def rows(spans, parent="p.wav", text="ref"):
    return [
        {
            "id": "r0",
            "text": text,
            "audio_path": f"{MEMBER}#{s}:{e}",
            "original_audio_path": f"{parent}#{s}:{e}",
            "parent_audio_path": parent,
            "seg_index": i,
            "n_segments": len(spans),
            "seg_start": s,
            "seg_end": e,
        }
        for i, (s, e) in enumerate(spans)
    ]


def spans_of(out):
    return [split_selector(r["audio_path"])[1:] for r in out]


def test_overlap_extends_each_start_by_exact_overlap():
    out = overlap_parent(rows([(0.0, 25.86), (25.62, 52.12), (55.0, 80.0), (300.0, 320.0)]), 5.0)
    # Gap 2.88 s -> start moves back 5 s (overlap 2.12 s); a 220 s gap adds no audio.
    assert spans_of(out) == [(0.0, 25.86), (20.86, 52.12), (50.0, 80.0), (295.0, 320.0)]
    assert [r["seg_index"] for r in out] == [0, 1, 2, 3]
    assert all(r["n_segments"] == 4 and r["text"] == "ref" for r in out)
    assert out[1]["original_audio_path"] == "p.wav#20.86:52.12"
    assert out[1]["seg_start"] == 20.86


def test_overlap_never_starts_before_previous_start():
    out = overlap_parent(rows([(0.0, 3.0), (2.9, 30.0)]), 5.0)
    assert spans_of(out) == [(0.0, 3.0), (0.0, 30.0)]


def test_merge_uses_only_original_cuts_and_respects_limit():
    src = rows([(0.0, 25.0), (24.8, 40.0), (40.0, 52.0), (52.0, 80.0), (80.0, 95.0)])
    out = merge_parent(src, 45.0)
    assert spans_of(out) == [(0.0, 40.0), (40.0, 80.0), (80.0, 95.0)]
    assert all(e - s <= 45.0 for s, e in spans_of(out))
    assert spans_of(merge_parent(src, 60.0)) == [(0.0, 52.0), (52.0, 95.0)]
    # A single over-long presegment is kept as is.
    assert spans_of(merge_parent(rows([(0.0, 50.0), (50.0, 60.0)]), 45.0)) == [(0.0, 50.0), (50.0, 60.0)]


def test_transform_groups_by_parent_and_rejects_inconsistent_rows():
    data = rows([(0.0, 20.0), (20.0, 40.0)], "a.wav") + rows([(0.0, 30.0)], "b.wav")
    out = transform(list(reversed(data)), "merge", 60.0)
    assert [(r["parent_audio_path"], r["n_segments"]) for r in out] == [("b.wav", 1), ("a.wav", 1)]
    bad = rows([(0.0, 20.0), (20.0, 40.0)])
    bad[1]["text"] = "other"
    with pytest.raises(ValueError):
        transform(bad, "overlap", 5.0)


def test_seam_dedup_keeps_one_copy_longest_first():
    texts = ["we saw the results.", "The results were good", "good news", ""]
    out, removed = seam_dedup(texts)
    assert out == ["we saw the results.", "were good", "news", ""]
    assert removed == 3
    # Comparison runs against the last non-empty kept output.
    out, removed = seam_dedup(["a b c", "", "c d"])
    assert out == ["a b c", "", "d"] and removed == 1
    assert seam_dedup(["x y z w", "x y z"])[1] == 0


def test_lcs_pairs():
    assert lcs_pairs(list("abcde"), list("xbcdy")) == [(1, 0 + 1), (2, 2), (3, 3)]
    assert lcs_pairs(["", "a"], ["", "a"]) == [(1, 1)]


def test_overlap_merge_removes_duplicated_overlap_words():
    a = "one two three four five six seven eight nine ten"
    b = "eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen"
    merged, info = overlap_merge([a, b], [(0.0, 10.0), (7.0, 17.0)])
    assert merged == "one two three four five six seven eight nine ten eleven twelve thirteen " \
        "fourteen fifteen sixteen seventeen"
    assert info["lcs"] == 1


def test_overlap_merge_conflict_resolved_by_side_nearer_centre():
    # Overlap 7..10 s; crossover near 8.5 s.  The early conflicting word is
    # taken from the previous segment and the late one from the current one.
    a = "w1 w2 w3 w4 w5 w6 w7 EARLYA mid LATEA"
    b = "EARLYB mid LATEB c4 c5 c6 c7 c8 c9 c10"
    merged, _ = overlap_merge([a, b], [(0.0, 10.0), (7.0, 17.0)])
    assert merged.split() == "w1 w2 w3 w4 w5 w6 w7 EARLYA mid LATEB c4 c5 c6 c7 c8 c9 c10".split()


def test_overlap_merge_without_overlap_or_matches():
    assert overlap_merge(["a b", "c d"], [(0.0, 2.0), (2.0, 4.0)])[0] == "a b c d"
    merged, info = overlap_merge(["p1 p2 p3 p4", "q1 q2 q3 q4"], [(0.0, 4.0), (2.0, 6.0)])
    assert info["time"] == 1 and merged.split() == ["p1", "p2", "p3", "q2", "q3", "q4"]
    assert overlap_merge(["a b", "", "c"], [(0, 2), (1, 3), (5, 7)])[0] == "a b c"


def test_paired_bootstrap_identical_runs_and_sign():
    ref = [100] * 20
    same = paired_bootstrap({"x": ([5] * 20, [5] * 20, ref)}, reps=200)
    assert same["x"]["delta"] == 0 and same["x"]["ci95"] == [0.0, 0.0]
    worse = paired_bootstrap({"x": ([6] * 20, [5] * 20, ref), "y": ([5] * 20, [5] * 20, ref)}, reps=200)
    assert worse["x"]["delta"] == pytest.approx(0.01)
    assert worse["mean"]["delta"] == pytest.approx(0.005)
    assert worse["mean"]["ci95"][0] == pytest.approx(0.005)


def test_bins_and_cut_distance():
    assert [bin_of(d) for d in (0, 1, 2, 3, 4, 7, 8, 15, 16, 99)] == [
        "0-1", "0-1", "2-3", "2-3", "4-7", "4-7", "8-15", "8-15", ">=16", ">=16"]
    cuts = [10]
    assert cut_distance(9, cuts) == 0 and cut_distance(10, cuts) == 0
    assert cut_distance(12, cuts) == 2 and cut_distance(7, cuts) == 2
    assert cut_distance(3, []) == 10**9


def test_alignment_helpers():
    ref = "a b c d".split()
    hyp = "a x c d e".split()
    events = error_events(ref, hyp)
    assert sorted(op for op, _, _ in events) == ["I", "S"]
    mapping = hyp_to_ref_map(ref, hyp)
    assert mapping[0] == 0 and mapping[2] == 2 and mapping[-1] == 4


def test_entity_and_number_classes():
    vocab = entity_vocabulary("Welcome to Travelers. Our CEO Alan Schnitzer spoke. We met alan? no.", str.lower)
    assert "schnitzer" in vocab and "ceo" in vocab
    assert "welcome" not in vocab and "alan" not in vocab
    assert word_class("2020", vocab) == "number"
    assert word_class("schnitzer", vocab) == "entity"
    assert word_class("spoke", vocab) == "other"


def test_bootstrap_reproducible():
    data = {"x": (np.arange(10), np.arange(10)[::-1], np.full(10, 50))}
    assert paired_bootstrap(data, reps=50, seed=3) == paired_bootstrap(data, reps=50, seed=3)
