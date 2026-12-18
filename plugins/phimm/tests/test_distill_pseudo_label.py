"""Teacher pseudo-label filtering for distillation."""

import pytest

from recipe.phimm.tools.distill_pseudo_label import build, teacher_text

HEADER = "<src=English><tgt=English>\n<VERBATIM>\n"


def _result(index, source_id, raw, n_err, n_ref=10):
    return {"sample_id": index, "source_id": source_id, "raw": raw, "scores": {"n_err": n_err, "n_ref": n_ref}}


def test_keeps_rows_below_threshold_and_replaces_text():
    sources = [
        {"id": "a", "text": "ref a", "audio_length": 10.0},
        {"id": "b", "text": "ref b", "audio_length": 20.0},
        {"id": "c", "text": "ref c", "audio_length": 30.0},
        {"id": "d", "text": "", "audio_length": 40.0},
    ]
    results = [
        _result(0, "b", [HEADER + "hyp b"], n_err=1),  # 10% -> dropped (strictly below)
        _result(1, "a", HEADER + "hyp a", n_err=0),
        _result(2, "c", "<src=English><tgt=English>\n<LEXICAL>\nhyp c", n_err=0),
        _result(3, "d", HEADER + "x", n_err=0, n_ref=0),
    ]
    kept, summary = build(results, sources, max_wer=0.10)
    assert kept == [{"id": "a", "text": "hyp a", "audio_length": 10.0, "reference_text": "ref a", "teacher_wer": 0.0}]
    assert summary["rows"] == 4 and summary["kept_rows"] == 1
    assert summary["kept_hour_ratio"] == pytest.approx(10 / 100)
    assert summary["dropped"] == {"wer_at_or_above_threshold": 1, "noncanonical_format": 1, "empty_reference": 1}
    assert summary["teacher_corpus_wer_all"] == pytest.approx(1 / 30)


def test_rejects_unmatched_or_partial_results():
    sources = [{"id": "a", "text": "r"}, {"id": "b", "text": "r"}]
    with pytest.raises(ValueError):
        build([_result(0, "a", HEADER + "x", 0)], sources, 0.1)
    with pytest.raises(ValueError):
        build([_result(0, "a", HEADER + "x", 0), _result(1, "a", HEADER + "x", 0)], sources, 0.1)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (HEADER + " hello world \n", "hello world"),
        ([HEADER + "hi"], "hi"),
        ([HEADER + "a", HEADER + "b"], None),
        (HEADER, None),
        ("hello", None),
    ],
)
def test_teacher_text(raw, expected):
    assert teacher_text(raw) == expected
