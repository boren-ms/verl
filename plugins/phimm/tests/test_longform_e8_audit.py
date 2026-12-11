"""Exercise the E8 token, repetition, and trailing-deletion diagnostics."""

import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def audit():
    return runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "longform_e8_analysis.py"))


@pytest.mark.parametrize(
    "words, expected",
    [
        ("one two three four " * 3, True),
        ("one two three four " * 2, False),
        ("one two three four x one two three four y one two three four", False),
        ("one two three four five six seven eight nine ten eleven twelve", False),
    ],
)
def test_consecutive_fourgram_repetition(audit, words, expected):
    assert audit["repeated_fourgram"](words.split()) is expected


def test_recording_audit_uses_raw_token_counts_and_flags_deleted_tail(audit):
    from recipe.phimm.tools.longform_merge import score

    reference = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    hypothesis = "alpha bravo charlie delta echo"
    counts = score(hypothesis, reference)
    detail = {
        "reward_model": {"ground_truth": reference},
        "segment_outputs": [hypothesis],
        "asr_segments": [{"audio_path": "audio.wav#0:180"}],
        "segment_token_counts": [{"prompt_tokens": 2290, "response_tokens": 1536}],
    }
    record = audit["analyze_recording"](("E8-180", "earnings21", "audio.wav", detail, counts, 3600, 1536))
    assert record["counts"]["n_del"] == 5
    assert record["audit"]["tail20_deleted"] == 1
    assert record["audit"]["at_response_cap"] == 1
    assert record["audit"]["at_prompt_cap"] == 0
    assert record["maxima"]["max_prompt_tokens"] == 2290
    assert record["duration_bin"] == ">=60 min"


def test_empty_hypothesis_remains_in_audit_denominator(audit):
    from recipe.phimm.tools.longform_merge import score

    reference = "alpha bravo charlie delta echo"
    detail = {
        "reward_model": {"ground_truth": reference},
        "segment_outputs": [""],
        "asr_segments": [{"audio_path": "audio.wav#0:30"}],
    }
    record = audit["analyze_recording"](("E7", "earnings21", "audio.wav", detail, score("", reference), 30, 512))
    assert record["audit"]["segments"] == 1
    assert record["audit"]["empty_clean_output"] == 1
    assert record["audit"]["tail_audit_eligible"] == 0


def test_empty_duration_bucket_preserves_zero_counts(audit):
    row = audit["summarize"]([])
    assert row == {"n_err": 0, "n_ref": 0, "n_ins": 0, "n_del": 0, "n_sub": 0, "recordings": 0, "wer": 0.0}
