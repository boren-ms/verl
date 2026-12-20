"""Check manifest-only segment accounting without accessing remote training data."""

import runpy
from pathlib import Path

import pytest

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_opd2b_sc23_mix.py"))


def test_counts_parent_chains_without_flattening_or_inventing_updates():
    rows = [
        {"data_source": "org", "audio_path": "one"},
        {"data_source": "sc23", "audio_path": ["two", "three"]},
        {"data_source": "sc23", "audio_path": ["four", "five", "six"]},
        {"data_source": "org", "audio_path": ["seven"]},
    ]
    report = audit["summarize_rows"](rows, 2, 2, 16, 7, 200)
    assert report["parent_rows"] == 4
    assert report["physical_segments"] == 7
    assert report["segments_per_step"] == {"mean": 3.5, "min": 3, "max": 4}
    assert report["physical_segments_by_source"] == {"org": 2, "sc23": 5}
    assert report["expected_actor_updates"] == 2
    assert [row["global_step"] for row in report["steps"]] == [201, 202]
    assert [row["dp_padding_replies"] for row in report["steps"]] == [1, 6]


def test_only_consumed_prefix_enters_the_audit_fingerprint():
    rows = [{"data_source": "org", "audio_path": "one"}, {"data_source": "org", "audio_path": "two"}]
    first = audit["summarize_rows"](rows, 1, 1, 16, 8)
    second = audit["summarize_rows"](rows[:1], 1, 1, 16, 8)
    assert first == second


def test_short_or_empty_parent_data_fails_closed():
    with pytest.raises(ValueError, match="Expected"):
        audit["summarize_rows"]([], 65, 426, 16, 8)
    with pytest.raises(ValueError, match="zero segments"):
        audit["summarize_rows"]([{"data_source": "sc23", "audio_path": []}], 1, 1, 16, 8)
