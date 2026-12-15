import unittest

from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from scripts.e22_hard_segs.bridge_audit import NORMALIZE, PRESERVE, insertion_audit, word_categories


class BridgeTests(unittest.TestCase):
    def test_hesitation_raw_and_scored_distinction(self):
        self.assertEqual(NORMALIZE("um hello uh world"), "hello world")
        self.assertEqual(PRESERVE("um hello uh world"), "um hello uh world")
        self.assertEqual(measure_openasr_en_wer("hello world", "um hello uh world")["n_del"], 0)

    def test_style_categories_do_not_double_count(self):
        categories = word_categories("i i think you know".split())
        self.assertEqual(categories[1], "adjacent_repeat")
        self.assertEqual(sum(value == "discourse_candidate" for value in categories.values()), 2)

    def test_inserted_repetition_alignment_and_content_separation(self):
        counts, _ = insertion_audit("we are ready", "we are we are ready")
        self.assertEqual(counts["adjacent_repeat"], 2)
        counts, _ = insertion_audit("hello world", "hello you know world")
        self.assertEqual(counts["discourse_candidate"], 2)
        counts, _ = insertion_audit("hello world", "hello wonderful world")
        self.assertEqual(counts["other_unverified"], 1)


if __name__ == "__main__":
    unittest.main()
