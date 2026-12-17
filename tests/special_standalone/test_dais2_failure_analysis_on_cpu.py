"""Synthetic CPU checks; no gated data, model, or network access."""

import unittest

from scripts.dais2_inference.failure_analysis import (
    aggregate,
    check_close,
    raw_content,
    raw_format_diagnostics,
    timeline_parts,
)


class FailureAnalysisTest(unittest.TestCase):
    def test_speakerless_transcript_is_not_empty(self):
        windows = [{"raw": "[0.12]Saya ingin berbicara.[3.24]", "offset": 0}]
        self.assertEqual(raw_content(windows), ["Saya ingin berbicara."])
        self.assertTrue(raw_format_diagnostics(windows)["missing_speaker"])
        self.assertEqual(raw_format_diagnostics(windows)["raw_last_marker_s"], 3.24)

    def test_missing_timestamps_with_speaker_labels(self):
        windows = [{"raw": "[0.00][S01]Xin chào[S02]Chào bạn", "offset": 90}]
        diagnostics = raw_format_diagnostics(windows)
        self.assertTrue(diagnostics["missing_timestamp"])
        self.assertFalse(diagnostics["missing_speaker"])
        self.assertEqual(diagnostics["raw_last_marker_s"], 90)

    def test_overlap_miss_and_pauses(self):
        reference = [(0, 1, "one"), (0.5, 1, "two"), (2, 3, "one")]
        hypothesis = [(0, 4, "predicted")]
        original = [(0, 3, "one")]
        parts = timeline_parts(reference, hypothesis, original, 4)
        self.assertEqual(parts["den_s"], 2.5)
        self.assertEqual(parts["miss_overlap_s"], 0.5)
        self.assertEqual(parts["miss_nonoverlap_s"], 0)
        self.assertEqual(parts["fa_pause_s"], 1)
        self.assertEqual(parts["fa_outside_original_s"], 1)
        self.assertEqual(parts["fa_not_pause_s"], 1)

    def test_same_speaker_overlap_is_union(self):
        parts = timeline_parts([(0, 2, "one"), (1, 3, "one")], [], [], 4)
        self.assertEqual(parts["den_s"], 3)
        self.assertEqual(parts["miss_overlap_s"], 0)
        self.assertEqual(parts["miss_nonoverlap_s"], 3)
        self.assertEqual(dict(parts)["miss_overlap_s"], 0)

    def test_extra_speakers_are_not_pauses(self):
        parts = timeline_parts([(0, 1, "one")], [(0, 1, "first"), (0, 1, "second")], [(0, 1, "one")], 1)
        self.assertEqual(parts["fa_extra_speaker_s"], 1)
        self.assertEqual(parts["fa_not_pause_s"], 1)
        self.assertEqual(parts["fa_pause_s"], 0)

    def test_clip_to_evaluation_region(self):
        parts = timeline_parts([(-1, 2, "one")], [(2, 6, "predicted")], [], 4)
        self.assertEqual(parts["den_s"], 2)
        self.assertEqual(parts["fa_not_pause_s"], 2)

    def test_protocol_collar_and_overlap_exclusion(self):
        reference = [(1, 3, "one"), (2, 4, "two")]
        parts = timeline_parts(reference, [], reference, 5, collar=0.25, skip_overlap=True)
        self.assertEqual(parts["den_s"], 1)
        self.assertEqual(parts["miss_nonoverlap_s"], 1)
        self.assertEqual(parts["miss_overlap_s"], 0)

    def test_aggregate_uses_primitives(self):
        rows = [{"den_s": 1, "error_s": 1}, {"den_s": 9, "error_s": 0}]
        self.assertAlmostEqual(aggregate(rows)["error_rate"], 0.1)

    def test_mismatch_fails_closed(self):
        with self.assertRaises(ValueError):
            check_close(1, 2, "synthetic")


if __name__ == "__main__":
    unittest.main()
