"""Paired bootstrap: published long-form numbers are reproduced exactly from per-recording counts."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from recipe.phimm.analysis.bootstrap import counts_from_details, counts_from_table, main, paired_bootstrap

DATA = Path(__file__).parent / "data" / "analysis"
CORPORA = ["earnings21", "earnings22", "coraal"]


def _row(rows, corpus):
    return next(r for r in rows if r["corpus"] == corpus)


def test_reproduces_longform_e8_round4():
    """asr-exp-results longform-asr/runs/s1400-e8-h0-longer-20261211/data/bootstrap.csv (2,000 reps, seed 0).

    The published table came from ``longform_merge.paired_bootstrap`` on ``exp/longform-asr``.
    Units are recording ranks (sorted parent paths), which keeps the random stream identical.
    """
    counts = counts_from_table(DATA / "longform_e8_counts.csv")
    published = {
        ("E4", "earnings21"): (0.8942503734155907, 0.6717456507521321, 1.1511862251848046),
        ("E4", "earnings22"): (0.4595628454226383, 0.346948637558451, 0.5989131346730755),
        ("E4", "coraal"): (0.6724701764082728, 0.5546598373225656, 0.8109115223784512),
        ("E4", "mean"): (0.6754277984155006, 0.5782368660978366, 0.7808363187534685),
        ("E7", "earnings21"): (0.9415357741871778, 0.7202198497367931, 1.1965995459598633),
        ("E7", "mean"): (0.6786562416709332, 0.5826401047278997, 0.7858835178719072),
    }
    for (baseline, corpus), expected in published.items():
        rows = paired_bootstrap(counts, [(baseline, "E8-90")], corpora=CORPORA, reps=2000, seed=0)
        r = _row(rows, corpus)
        assert (r["delta_pp"], r["ci95_lo_pp"], r["ci95_hi_pp"]) == pytest.approx(expected, abs=1e-12)


def test_reproduces_ctx_mseg_single_random():
    """asr-exp-results ctx-mseg-rl/analysis/acl-long-offline-2026-12-11/bootstrap.csv, Single -> Random.

    20,000 reps, default_rng(394); README headline: -0.6537 [-0.7619, -0.5481] pp, WERR 6.3252%.
    """
    counts = counts_from_table(DATA / "ctx_single_random_counts.csv")
    rows = paired_bootstrap(counts, [("Single", "Random")], corpora=CORPORA, reps=20000, seed=394)
    mean = _row(rows, "mean")
    assert mean["baseline_wer"] == pytest.approx(10.334754135534595, abs=1e-12)
    assert mean["delta_pp"] == pytest.approx(-0.653694294553425, abs=1e-12)
    assert mean["ci95_lo_pp"] == pytest.approx(-0.7619126112453347, abs=1e-12)
    assert mean["ci95_hi_pp"] == pytest.approx(-0.5481414475645694, abs=1e-12)
    assert mean["relative_werr"] == pytest.approx(6.325204121748662, abs=1e-12)
    assert (mean["werr_ci95_lo"], mean["werr_ci95_hi"]) == pytest.approx((5.292789903308336, 7.39198825936973))
    e21 = _row(rows, "earnings21")
    assert (e21["ci95_lo_pp"], e21["ci95_hi_pp"]) == pytest.approx((-1.5098235699508997, -0.904160941739669))
    assert e21["significant"] and e21["n_units"] == 44


def _counts(errors_a, errors_b, refs, corpus="x"):
    return {
        "a": {corpus: {i: (e, r) for i, (e, r) in enumerate(zip(errors_a, refs, strict=True))}},
        "b": {corpus: {i: (e, r) for i, (e, r) in enumerate(zip(errors_b, refs, strict=True))}},
    }


def test_identical_systems_and_sign():
    counts = _counts([5] * 20, [5] * 20, [100] * 20)
    r = paired_bootstrap(counts, [("a", "b")], reps=200)[0]
    assert r["delta_pp"] == 0 and (r["ci95_lo_pp"], r["ci95_hi_pp"]) == (0, 0) and not r["significant"]
    counts = _counts([5] * 20, [6] * 20, [100] * 20)
    r = paired_bootstrap(counts, [("a", "b")], reps=200)[0]
    assert r["delta_pp"] == pytest.approx(1.0) and r["relative_werr"] == pytest.approx(-20.0)


def test_pooled_and_mean_aggregates_differ_by_weighting():
    counts = {
        s: {"big": {i: (e, 100) for i in range(10)}, "small": {i: (e2, 10) for i in range(10)}}
        for s, e, e2 in (("a", 10, 1), ("b", 10, 3))
    }
    mean = _row(paired_bootstrap(counts, [("a", "b")], reps=50), "mean")
    pooled = _row(paired_bootstrap(counts, [("a", "b")], reps=50, aggregate="pooled"), "pooled")
    assert mean["delta_pp"] == pytest.approx(10.0)  # (0 + 20) / 2
    assert pooled["delta_pp"] == pytest.approx(100 * 20 / 1100)


def test_unpaired_inputs_are_rejected():
    counts = _counts([1, 2], [1, 2], [10, 10])
    counts["b"]["x"][1] = (2, 11)
    with pytest.raises(ValueError, match="not paired"):
        paired_bootstrap(counts, [("a", "b")], reps=10)
    counts = _counts([1, 2], [1, 2], [10, 10])
    del counts["b"]["x"][1]
    with pytest.raises(ValueError, match="unit set differs"):
        paired_bootstrap(counts, [("a", "b")], reps=10)


def test_counts_from_val_data_gen_rows(tmp_path):
    for name, errs in (("base", (3, 4)), ("new", (2, 4))):
        for corpus in ("c1", "c2"):
            path = tmp_path / name / corpus / "0.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(
                "".join(
                    json.dumps(
                        {
                            "asr_detail": json.dumps(
                                {"audio_path": f"p{i}.wav#0:30", "extra_info": {"parent_audio_path": f"p{i}.wav"}}
                            ),
                            "asr_data_source": corpus,
                            "n_err": e,
                            "n_ref": 20,
                        }
                    )
                    + "\n"
                    for i, e in enumerate(errs)
                )
            )
    counts = counts_from_details(str(tmp_path / "new" / "{corpus}" / "0.jsonl"), ["c1", "c2"])
    assert counts["c1"] == {"p0.wav": (2, 20), "p1.wav": (4, 20)}
    out = tmp_path / "out.csv"
    main(
        [
            "--run",
            f"base={tmp_path}/base/{{corpus}}/0.jsonl",
            "--run",
            f"new={tmp_path}/new/{{corpus}}/0.jsonl",
            "--corpora",
            "c1",
            "c2",
            "--baseline",
            "base",
            "--reps",
            "100",
            "--out-csv",
            str(out),
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    rows = list(csv.DictReader(out.open()))
    assert [r["corpus"] for r in rows] == ["c1", "c2", "mean"]
    assert float(rows[-1]["delta_pp"]) == pytest.approx(-2.5)
    assert "verl_commit" in json.loads((tmp_path / "out.json").read_text())["scorer"]


def test_missing_counts_raise(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"id": "u1", "ref": "a", "hyp": "a"}) + "\n")
    with pytest.raises(ValueError, match="n_err"):
        counts_from_details(str(path), [])


@pytest.mark.parametrize(
    "module",
    [
        "bootstrap",
        "dsi",
        "cutbin",
        "longform",
        "diar.meeting_eval",
        "diar.der",
        "diar.davidai_score",
        "diar.error_breakdown",
    ],
)
def test_cli_help(module):
    result = subprocess.run(
        [sys.executable, "-m", f"recipe.phimm.analysis.{module}", "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
