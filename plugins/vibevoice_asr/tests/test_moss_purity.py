import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.rl_score import WindowOutput, trajectory_reward, window_purity


def test_pure_segment():
    assert window_purity([(0, 4, "A")], [Segment(0, 4, "S00", "hello")], 0, 4) == 1.0


def test_half_contamination():
    reference = [(0, 2, "A"), (2, 4, "B")]
    assert window_purity(reference, [Segment(0, 4, "S00", "hello")], 0, 4) == 0.5


def test_empty_reference_segments_do_not_contribute():
    reference = [(0, 2, "A"), (2, 4, "B")]
    hypothesis = [Segment(0, 4, "S00", "hello"), Segment(4, 10, "S01", "noise")]
    assert window_purity(reference, hypothesis, 0, 10) == 0.5
    assert window_purity([], hypothesis, 0, 10) == 1.0
    assert window_purity(reference, [], 0, 10) == 1.0


def test_duration_weighting_and_window_clipping():
    reference = [(0, 2, "A"), (2, 4, "B"), (4, 6, "C")]
    hypothesis = [Segment(-2, 4, "S00", "mixed"), Segment(4, 8, "S01", "pure")]
    assert window_purity(reference, hypothesis, 0, 6) == pytest.approx(4 / 6)
    assert window_purity(reference, hypothesis, 0, 2) == 1.0


def test_reference_overlap_counts_speaker_time_without_same_speaker_duplicates():
    reference = [(0, 4, "A"), (0, 2, "A"), (0, 4, "B")]
    assert window_purity(reference, [Segment(0, 4, "S00", "hello")], 0, 4) == 0.5


def test_purity_is_label_permutation_invariant():
    reference = [(0, 2, "A"), (2, 4, "B")]
    assert window_purity(reference, [Segment(0, 4, "renamed", "hello")], 0, 4) == 0.5


def test_reward_is_mean_of_penalized_windows():
    reference = [(0, 2, "A"), (2, 4, "B"), (4, 8, "A")]
    windows = [
        WindowOutput(0, 0, 4, [Segment(0, 4, "S00", "hello")]),
        WindowOutput(1, 4, 8, [Segment(4, 8, "S00", "world")]),
    ]
    baseline = trajectory_reward(windows, reference, [], mode="win")
    penalized = trajectory_reward(windows, reference, [], mode="win", purity_weight=0.5)
    assert baseline["win_purity"] == 0.75
    assert penalized["score"] == pytest.approx(baseline["score"] - 0.125)
    assert penalized["r_win"] == baseline["r_win"]
    windows[0].valid = False
    assert trajectory_reward(windows, reference, [], mode="win", purity_weight=0.5)["score"] == 0


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        trajectory_reward([], [], [], mode="win", purity_weight=weight)
