import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.rl_score import WindowOutput, der_counts, score_span, trajectory_reward

REFERENCE = [(0.0, 10.0, "A"), (4.0, 6.0, "B")]
MISSING_SECOND = [Segment(0.0, 10.0, "x", "")]
CORRECT_OVERLAP = [*MISSING_SECOND, Segment(4.0, 6.0, "y", "")]


def test_overlap_miss_includes_second_speaker_and_keeps_collar():
    counts = der_counts(REFERENCE, [(0.0, 10.0, "x")], 0.0, 10.0, skip_overlap=False)
    assert counts["ref"] == pytest.approx(10.0)
    assert counts["miss"] == pytest.approx(1.5)
    assert counts["fa"] == counts["conf"] == 0.0
    assert counts["der"] == pytest.approx(0.15)
    legacy = der_counts(REFERENCE, [(0.0, 10.0, "x")], 0.0, 10.0)
    assert legacy["ref"] == pytest.approx(7.0)
    assert legacy["miss"] == legacy["der"] == 0.0


def test_correct_overlap_improves_rwin_without_changing_text_reward():
    missing = trajectory_reward([WindowOutput(0, 0.0, 10.0, MISSING_SECOND)], REFERENCE, [], mode="win")
    correct = trajectory_reward([WindowOutput(0, 0.0, 10.0, CORRECT_OVERLAP)], REFERENCE, [], mode="win")
    assert missing["win_miss_s"] == pytest.approx(1.5)
    assert correct["win_miss_s"] == correct["win_der"] == 0.0
    assert missing["win_cpwer"] == correct["win_cpwer"] == 0.0
    assert missing["score"] == pytest.approx(0.925)
    assert correct["score"] == pytest.approx(1.0)


def test_default_span_and_linked_monitoring_keep_legacy_protocol(monkeypatch):
    import vibevoice_asr.moss.rl_score as reward_module

    monkeypatch.setattr(reward_module, "link_windows", lambda *args, **kwargs: {"w000_x": "spk00"})
    window = WindowOutput(0, 0.0, 10.0, MISSING_SECOND)
    assert score_span(REFERENCE, [], MISSING_SECOND, 0.0, 10.0)["der"] == 0.0
    main = trajectory_reward([window], REFERENCE, [], mode="main", embed=object())
    win = trajectory_reward([window], REFERENCE, [], mode="win", embed=object())
    assert main["win_der"] == main["lnk_der"] == win["lnk_der"] == 0.0
    assert main["score"] == pytest.approx(1.5)
    assert win["win_der"] == pytest.approx(0.15)


def test_nonoverlapping_reference_and_invalid_window_are_unchanged():
    reference = [(0.0, 10.0, "A")]
    window = WindowOutput(0, 0.0, 10.0, MISSING_SECOND)
    legacy = score_span(reference, [], MISSING_SECOND, 0.0, 10.0)
    result = trajectory_reward([window], reference, [], mode="win")
    assert result["score"] == legacy["score"] == 1.0
    invalid = WindowOutput(0, 0.0, 10.0, CORRECT_OVERLAP, valid=False)
    assert trajectory_reward([invalid], REFERENCE, [], mode="win")["score"] == 0.0
