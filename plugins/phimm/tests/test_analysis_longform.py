"""D/S/I, cut-distance bins and long-form merge helpers."""

import json
import random

import pytest

from recipe.phimm.analysis import cutbin, dsi, longform


def test_dsi_counts_match_scorer_and_compounds():
    from recipe.phimm.reward.asr_eval import measure_openasr_en_wer

    ref, hyp = "the white paper is here today", "the whitepaper is hear"
    m = measure_openasr_en_wer(hyp, ref)
    c = dsi.dsi_counts(m["normalized_ref"].split(), m["normalized_hyp"].split())
    assert (c["D"], c["S"], c["I"], c["errors"]) == (m["n_del"], m["n_sub"], m["n_ins"], m["n_err"]) == (1, 1, 0, 2)
    assert dsi.dsi_counts([], ["x"])["errors"] == 0


def test_kaldialign_events_total_official_counts():
    rng = random.Random(394)
    vocab = ["a", "b", "c", "ab", "bc", "abc", "the", "there", "re"]
    for _ in range(500):
        ref = [rng.choice(vocab) for _ in range(rng.randrange(1, 30))]
        hyp = [rng.choice(vocab) for _ in range(rng.randrange(30))]
        events = dsi.error_events(ref, hyp)
        counts = dsi.dsi_counts(ref, hyp)
        assert [sum(op == k for op, _, _ in events) for k in "DSI"] == [counts["D"], counts["S"], counts["I"]]
        assert all(0 <= anchor < len(ref) for _, anchor, _ in events)


def test_levenshtein_events_match_published_anchor_rule():
    ref = "a b c d".split()
    events = dsi.error_events(ref, "a x c d e".split(), aligner="levenshtein")
    assert events == [("S", 1, "b"), ("I", 3, "e")]  # trailing insertion clipped to the last word
    assert dsi.error_events(ref, "b c d".split(), aligner="levenshtein") == [("D", 0, "a")]
    with pytest.raises(ValueError):
        dsi.error_events(ref, ref, aligner="nope")


def test_segment_attribution_assigns_deletions_to_previous_segment():
    ref = "a b c d e f".split()
    counts = dsi.segment_attribution(ref, [["a", "b"], ["d", "x", "f", "g"]])
    # c deleted after segment 0's last word; e -> x substituted, g inserted in segment 1.
    assert counts == [[0, 1, 0, 3], [1, 0, 1, 3]]
    assert sum(c[3] for c in counts) == len(ref)


def _val_row(parent, reference, outputs, spans, n_err=None, source="c1"):
    detail = {
        "audio_path": f"{parent}#0:1",
        "extra_info": {"parent_audio_path": parent},
        "reward_model": {"ground_truth": reference},
        "segment_outputs": outputs,
        "asr_segments": [{"audio_path": f"{parent}#{s}:{e}"} for s, e in spans],
    }
    row = {"asr_detail": json.dumps(detail), "asr_data_source": source}
    if n_err is not None:
        row.update(n_err=n_err, n_ref=len(reference.split()))
    return row


def test_dsi_cli(tmp_path):
    path = tmp_path / "c1.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _val_row(
                    "p1.wav", "alpha beta gamma delta", ["alpha beta", "delta epsilon"], [(0, 1), (1, 2)], n_err=2
                ),
                _val_row("p2.wav", "hello world", ["hello world"], [(0, 1)], n_err=1),
            ]
        )
    )
    dsi.main(["--input", f"m={tmp_path}/{{corpus}}.jsonl", "--corpora", "c1", "--out-dir", str(tmp_path / "o")])
    units = (tmp_path / "o" / "dsi_units.csv").read_text().splitlines()
    assert "p1.wav" in units[1] and units[1].split(",")[3:6] == ["1", "0", "1"] and units[1].endswith("True")
    assert units[2].endswith("False")  # p2 stored n_err=1 differs from the rescored 0
    assert "WER" in (tmp_path / "o" / "dsi_summary.csv").read_text()


def test_bins_and_cut_distance():
    assert [cutbin.bin_of(d) for d in (0, 1, 2, 3, 4, 7, 8, 15, 16, 99)] == [
        "0-1",
        "0-1",
        "2-3",
        "2-3",
        "4-7",
        "4-7",
        "8-15",
        "8-15",
        ">=16",
        ">=16",
    ]
    assert cutbin.cut_distance(9, [10]) == 0 and cutbin.cut_distance(10, [10]) == 0
    assert cutbin.cut_distance(12, [10]) == 2 and cutbin.cut_distance(7, [10]) == 2
    assert cutbin.cut_distance(3, []) == cutbin.FAR
    mapping = cutbin.hyp_to_ref_map("a b c d".split(), "a x c d e".split())
    assert mapping[0] == 0 and mapping[2] == 2 and mapping[-1] == 4


def test_entity_and_number_classes():
    vocab = cutbin.entity_vocabulary("Welcome to Travelers. Our CEO Alan Schnitzer spoke. We met alan? no.", str.lower)
    assert "schnitzer" in vocab and "ceo" in vocab
    assert "welcome" not in vocab and "alan" not in vocab
    assert cutbin.word_class("2020", vocab) == "number"
    assert cutbin.word_class("schnitzer", vocab) == "entity"
    assert cutbin.word_class("spoke", vocab) == "other"


def test_consensus_cuts_and_recording_bins():
    norm = str.lower
    reference = " ".join(f"w{i}" for i in range(20))
    a = [" ".join(f"w{i}" for i in range(10)), " ".join(f"w{i}" for i in range(10, 20))]
    b = [" ".join(f"w{i}" for i in range(9)), " ".join(f"w{i}" for i in range(10, 20))]  # deletes w9 at the seam
    cuts, dropped, _ = cutbin.consensus_cuts(reference.split(), {"a": a, "b": b}, norm)
    assert cuts == [9] or cuts == [10]
    rec = cutbin.bin_recording(reference, {"a": a, "b": b}, norm)
    assert rec["cuts"] == 1 and sum(rec["words"].values()) == 20
    assert sum(rec["errors"]["a"].values()) == 0
    assert dict(rec["errors"]["b"]) == {("0-1", "number", "D"): 1}  # "w9" contains a digit
    rows = cutbin.table([rec], ["a", "b"], "all")
    near = next(r for r in rows if r["model"] == "b" and r["distance"] == "0-1")
    assert near["D"] == 1 and near["N"] == 4
    with pytest.raises(ValueError, match="segmentation"):
        cutbin.consensus_cuts(["x"], {"a": ["x"], "b": ["x", "y"]}, norm)


def test_seam_dedup_keeps_one_copy_longest_first():
    out, removed = longform.seam_dedup(["we saw the results.", "The results were good", "good news", ""])
    assert out == ["we saw the results.", "were good", "news", ""] and removed == 3
    out, removed = longform.seam_dedup(["a b c", "", "c d"])
    assert out == ["a b c", "", "d"] and removed == 1
    assert longform.seam_dedup(["x y z w", "x y z"])[1] == 0


def test_overlap_merge():
    a = "one two three four five six seven eight nine ten"
    b = "eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen"
    merged, info = longform.overlap_merge([a, b], [(0.0, 10.0), (7.0, 17.0)])
    assert merged.split() == (a + " eleven twelve thirteen fourteen fifteen sixteen seventeen").split()
    assert info["lcs"] == 1
    a = "w1 w2 w3 w4 w5 w6 w7 EARLYA mid LATEA"
    b = "EARLYB mid LATEB c4 c5 c6 c7 c8 c9 c10"
    merged, _ = longform.overlap_merge([a, b], [(0.0, 10.0), (7.0, 17.0)])
    assert merged.split() == "w1 w2 w3 w4 w5 w6 w7 EARLYA mid LATEB c4 c5 c6 c7 c8 c9 c10".split()
    merged, info = longform.overlap_merge(["p1 p2 p3 p4", "q1 q2 q3 q4"], [(0.0, 4.0), (2.0, 6.0)])
    assert info["time"] == 1 and merged.split() == ["p1", "p2", "p3", "q2", "q3", "q4"]
    assert longform.overlap_merge(["a b", "", "c"], [(0, 2), (1, 3), (5, 7)])[0] == "a b c"
    assert longform.lcs_pairs(list("abcde"), list("xbcdy")) == [(1, 1), (2, 2), (3, 3)]


def test_longform_cli_end_to_end(tmp_path):
    ref = "alpha beta gamma delta epsilon zeta eta theta"
    runs = {
        "base": ["alpha beta gamma delta", "epsilon zeta eta theta"],
        "dup": ["alpha beta gamma delta", "delta epsilon zeta eta theta"],
    }
    for name, outputs in runs.items():
        for corpus in ("c1", "c2"):
            p = tmp_path / name / f"{corpus}.jsonl"
            p.parent.mkdir(exist_ok=True)
            p.write_text(
                "\n".join(json.dumps(_val_row(f"{corpus}-{i}.wav", ref, outputs, [(0, 4), (4, 8)])) for i in range(3))
            )
    out = tmp_path / "result.json"
    longform.main(
        [
            "--run",
            f"base={tmp_path}/base/{{corpus}}.jsonl",
            "--run",
            f"dup={tmp_path}/dup/{{corpus}}.jsonl",
            "--corpora",
            "c1",
            "c2",
            "--baseline",
            "base",
            "--dedup",
            "dup",
            "--bins",
            "base",
            "dup",
            "--reps",
            "50",
            "--workers",
            "1",
            "--out",
            str(out),
        ]
    )
    result = json.loads(out.read_text())["results"]
    assert result["base"]["mean_wer"] == 0
    assert result["dup"]["c1"]["n_ins"] == 3 and result["dup+dedup"]["mean_wer"] == 0
    assert result["dup+dedup"]["variant_info"]["removed_words"] == 6
    assert result["dup"]["vs_baseline"][-1]["delta_pp"] == pytest.approx(12.5)
