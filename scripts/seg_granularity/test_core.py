import unittest

from core import checked_pieces, fa_breakdown, oracle_pieces, reference_statistics, transcript_stream


def segment(start, end, speaker="one", text=""):
    return dict(start=start, end=end, speaker=speaker, text=text)


class TimingTests(unittest.TestCase):
    def test_oracle_preserves_overlap_and_removes_pause(self):
        reference = [segment(1, 2), segment(3, 4), segment(1.5, 2.5, "two")]
        self.assertEqual(oracle_pieces(0, 5, reference), [(1, 2.5), (3, 4)])

    def test_oracle_keeps_subthreshold_gap(self):
        self.assertEqual(oracle_pieces(0, 4, [segment(1, 2), segment(2.1, 3)]), [(1, 3)])

    def test_exact_threshold_splits(self):
        self.assertEqual(oracle_pieces(0, 4, [segment(1, 2), segment(2.2, 3)]), [(1, 2), (2.2, 3)])

    def test_oracle_empty_reference_removes_activity(self):
        self.assertEqual(oracle_pieces(0, 4, []), [])

    def test_breakdown_disjoint_and_same_speaker_overlap(self):
        reference = [segment(1, 2), segment(3, 4)]
        hypothesis = [segment(0, 5), segment(1, 2, "two"), segment(0, 1)]
        result = fa_breakdown(reference, hypothesis, 5)
        self.assertEqual(result, dict(interior=1, edge=2, other=1, miss=0, reference=2))

    def test_clipping_and_missing(self):
        result = fa_breakdown([segment(0, 4)], [segment(1, 2)], 3)
        self.assertEqual(result["reference"], 3)
        self.assertEqual(result["miss"], 2)

    def test_leading_false_alarm_is_not_an_internal_reference_gap(self):
        result = fa_breakdown([segment(1, 2), segment(3, 4)], [segment(2.2, 4)], 5)
        self.assertAlmostEqual(result["edge"], 0.8)
        self.assertEqual(result["interior"], 0)
        self.assertEqual(result["other"], 0)

    def test_separate_same_speaker_hypotheses_do_not_bridge_a_pause(self):
        result = fa_breakdown([segment(1, 2), segment(3, 4)], [segment(1, 2.4), segment(2.6, 4)], 5)
        self.assertAlmostEqual(result["edge"], 0.8)
        self.assertEqual(result["interior"], 0)

    def test_fragment_validation(self):
        original = segment(1, 5)
        self.assertEqual(len(checked_pieces(original, [(1, 2), (3, 5)])), 2)
        with self.assertRaises(ValueError):
            checked_pieces(original, [(1, 3), (2, 5)])
        with self.assertRaises(ValueError):
            checked_pieces(original, [(0, 3)])

    def test_transcript_keeps_original_order_and_labels(self):
        segments = [segment(1, 2, "one", "Hello"), segment(0, 1, "two", "世界")]
        self.assertEqual(transcript_stream(segments), {"one": ["Hello"], "two": ["世界"]})

    def test_reference_statistics_merge_same_speaker_overlap(self):
        gaps, lengths = reference_statistics([segment(0, 2), segment(1, 3), segment(4, 5)])
        self.assertEqual(gaps, [1])
        self.assertEqual(lengths, [3, 1])


if __name__ == "__main__":
    unittest.main()
