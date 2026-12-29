"""停顿诊断的无音频回归测试。"""

import random
import types
import unittest

import numpy as np
from core import fa_breakdown
from pause_core import (
    FRAME_SECONDS,
    acoustic_features,
    boundary_features,
    candidate_gaps,
    duration_bin,
    energy_references,
    fa_intervals,
    overlap_weights,
    silence_oracle,
    weighted_median,
)
from pause_diagnosis import reference_words, uvad_activity, verify_counts


def segment(start, end, speaker="s"):
    return dict(start=start, end=end, speaker=speaker)


class PauseIntervalsTest(unittest.TestCase):
    def test_hypothesis_boundary_does_not_bridge(self):
        reference = [segment(1, 2), segment(3, 4)]
        intervals, other = fa_intervals(reference, [segment(2.2, 4)], 5)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0]["category"], "edge")
        self.assertAlmostEqual(intervals[0]["duration_s"], 0.8)
        self.assertEqual(other, 0)

    def test_same_speaker_overlap_is_union(self):
        reference = [segment(1, 2), segment(3, 4)]
        intervals, other = fa_intervals(reference, [segment(0, 5), segment(1, 4)], 5)
        self.assertEqual(
            [(item["start"], item["end"], item["category"]) for item in intervals],
            [(0, 1, "edge"), (2, 3, "interior"), (4, 5, "edge")],
        )
        self.assertEqual(other, 0)

    def test_speakers_count_separately_and_other(self):
        reference = [segment(1, 2)]
        intervals, other = fa_intervals(reference, [segment(0, 3), segment(0, 3, "t")], 3)
        self.assertEqual(sum(item["duration_s"] for item in intervals), 4)
        self.assertEqual(other, 1)

    def test_random_fa_matches_frozen_definition(self):
        generator = random.Random(20261218)
        for _ in range(1000):
            groups = []
            for _ in range(2):
                segments = []
                for _ in range(generator.randrange(1, 9)):
                    start, end = sorted(generator.sample(range(-2, 42), 2))
                    segments.append(segment(start / 4, end / 4, str(generator.randrange(3))))
                groups.append(segments)
            reference, hypothesis = groups
            intervals, other = fa_intervals(reference, hypothesis, 10)
            expected = fa_breakdown(reference, hypothesis, 10)
            for category in ("interior", "edge"):
                self.assertAlmostEqual(
                    sum(item["duration_s"] for item in intervals if item["category"] == category), expected[category]
                )
            self.assertAlmostEqual(other, expected["other"])

    def test_oracle_removes_only_full_silent_gap(self):
        hypothesis = [segment(0, 5), segment(2.5, 5, "t")]
        gaps = [dict(start=2, end=3, label="silence"), dict(start=4, end=4.5, label="voiced")]
        self.assertEqual(silence_oracle(hypothesis, gaps), [segment(0, 2), segment(3, 5), segment(2.5, 5, "t")])

    def test_oracle_does_not_trim_edges(self):
        hypothesis = [segment(0, 5)]
        self.assertEqual(silence_oracle(hypothesis, []), hypothesis)

    def test_reference_gaps_use_global_union(self):
        reference = [segment(0, 1), segment(0.8, 1.1, "t"), segment(1.3, 2), segment(2.1, 3)]
        self.assertEqual(candidate_gaps(reference, 4), [(1.1, 1.3)])

    def test_duration_bins(self):
        self.assertEqual(
            [duration_bin(value) for value in (0.1, 0.2, 0.5, 1, 2, 2.01)],
            ["<0.2", "0.2-0.5", "0.5-1", "1-2", "1-2", ">2"],
        )


class PauseAcousticsTest(unittest.TestCase):
    def features(self, energy, probabilities, start=0, end=None):
        energy = np.array(energy, dtype=float)
        probabilities = None if probabilities is None else np.array(probabilities)
        duration = len(energy) * FRAME_SECONDS
        return acoustic_features(start, duration if end is None else end, energy, probabilities, -60, -20, duration)

    def test_quiet_low_energy_is_silence(self):
        self.assertEqual(self.features([-59] * 5, [0.1] * 5)["label"], "silence")

    def test_vad_quiet_high_energy_is_intermediate(self):
        self.assertEqual(self.features([-30] * 5, [0.1] * 5)["label"], "intermediate")

    def test_vad_voiced_even_low_energy_is_voiced(self):
        self.assertEqual(self.features([-59] * 5, [0.9] * 5)["label"], "voiced")

    def test_exact_probability_half_is_voiced(self):
        self.assertEqual(self.features([-59] * 5, [0.5] * 5)["label"], "voiced")

    def test_eighty_percent_threshold(self):
        self.assertEqual(self.features([-59] * 5, [0.1] * 4 + [0.9])["label"], "silence")

    def test_partial_frames_use_duration_weights(self):
        result = self.features([-59, -20], [0.1, 0.9], start=FRAME_SECONDS * 0.9)
        self.assertEqual(result["label"], "voiced")
        self.assertAlmostEqual(result["vad_quiet_fraction"], 1 / 11)

    def test_last_frame_weights_are_not_padded(self):
        selection, weights = overlap_weights(0, 0.04, 2, 0.04)
        self.assertEqual(selection, slice(0, 2))
        np.testing.assert_allclose(weights, [0.032, 0.008])

    def test_outside_audio_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.features([-59], [0.1], end=1)

    def test_energy_fallback(self):
        self.assertEqual(self.features([-59] * 5, None)["label"], "silence")
        self.assertEqual(self.features([-50] * 5, None)["label"], "voiced")
        self.assertEqual(self.features([-55] * 5, None)["label"], "intermediate")

    def test_reference_energy_uses_duration_not_count(self):
        energy = np.array([-60, -20, -20, -20, -20])
        noise, speech = energy_references(energy, [segment(0.02, 0.16)], 0.16, 0.16)
        self.assertEqual(speech, -20)
        self.assertAlmostEqual(noise, -44)

    def test_empty_weighted_median_rejected(self):
        with self.assertRaises(ValueError):
            weighted_median(np.array([1]), np.array([0]))

    def test_word_boundary_long_interval_is_not_all_near(self):
        result = boundary_features(1, 2, [dict(start=0, end=1), dict(start=2, end=3)])
        self.assertEqual(result["voiced_subtype"], "other")
        self.assertEqual(result["interval_boundary_distance_s"], 0)
        self.assertEqual(result["word_boundary_distance_s"], 0.5)

    def test_missing_word_times_are_not_fabricated(self):
        self.assertEqual(reference_words(dict(reference_words=[dict(speaker="s", text="word")])), [])
        self.assertEqual(boundary_features(0, 1, [])["voiced_subtype"], "unavailable")

    def test_scoring_guard(self):
        counts = dict(reference=10, miss=1, FA=2, conf=3)
        verify_counts(counts, counts)
        with self.assertRaises(ValueError):
            verify_counts(dict(counts, FA=2.1), counts)

    def test_uvad_no_activity_preserves_original(self):
        session = dict(audio="unused", transcript={}, hypothesis=[segment(0, 5)])
        e0 = types.SimpleNamespace(
            Audio=lambda path: types.SimpleNamespace(energy_db=lambda: []),
            vad_threshold=lambda energy, alpha: -50,
            vad_pieces=lambda *args: None,
        )
        self.assertEqual(uvad_activity(session, e0), session["hypothesis"])


if __name__ == "__main__":
    unittest.main()
