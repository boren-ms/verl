import unittest

from scripts.e22_hard_segs.filter_selected import alignment_audit
from scripts.e22_hard_segs.pilot_mix import proportional_counts


class FilterTests(unittest.TestCase):
    def test_hesitation_is_retained(self):
        result = alignment_audit('hello world', 'um hello world')
        self.assertEqual(result['n_ins'], 1)
        self.assertEqual(result['inserted_categories'], {'hesitation': 1})

    def test_threshold_is_strict(self):
        result = alignment_audit(' '.join(['word'] * 50), 'um ' + ' '.join(['word'] * 50))
        self.assertEqual(result['insertions_per_100_reference_words'], 2)
        self.assertFalse(result['insertions_per_100_reference_words'] < 2)

    def test_substitution_and_deletion_are_not_insertions(self):
        result = alignment_audit('hello nice world', 'hello earth')
        self.assertEqual(result['n_ins'], 0)
        self.assertEqual(result['n_del'], 1)
        self.assertEqual(result['n_sub'], 1)

    def test_empty_reference_fails_closed(self):
        with self.assertRaises(ValueError):
            alignment_audit('', 'hello')

    def test_proportional_rounding_preserves_total_and_tie_order(self):
        self.assertEqual(proportional_counts([1, 1, 1], 2), [1, 1, 0])
        self.assertEqual(proportional_counts([2, 3], 10), [4, 6])


if __name__ == '__main__':
    unittest.main()
