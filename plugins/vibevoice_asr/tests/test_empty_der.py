"""整集空 hypothesis 与已有 all-miss 口径一致，不改冻结协议。"""

import pytest

from vibevoice_asr.meeting_eval import score_der


def test_all_empty_hypothesis_preserves_reference_scored_time(tmp_path):
    reference = tmp_path / "reference.rttm"
    reference.write_text("SPEAKER one 1 1.0 4.0 <NA> <NA> speaker <NA> <NA>\n")
    hypothesis = tmp_path / "hypothesis.rttm"
    hypothesis.write_text("")
    uem = tmp_path / "reference.uem"
    uem.write_text("one 1 0 6\n")
    empty = score_der(reference, hypothesis, uem, ["one"])
    perfect = score_der(reference, reference, uem, ["one"])
    for setting, value in empty.items():
        row = value["per_session"]["one"]
        assert row["scored_speaker_time"] == perfect[setting]["per_session"]["one"]["scored_speaker_time"]
        assert row["missed_speaker_time"] == row["scored_speaker_time"]
        assert row["falarm_speaker_time"] == row["speaker_error_time"] == 0
        assert row["error_rate"] == pytest.approx(1.0)
        assert perfect[setting]["aggregate"]["error_rate"] == 0
