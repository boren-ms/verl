import unittest

from scripts.e22_hard_segs.pilot_figures import shared_rows


class PilotFigureTests(unittest.TestCase):
    def test_only_exact_shared_steps_with_values_are_compared(self):
        first = [{'step': 1, 'metric': .1}, {'step': 3, 'metric': .3}, {'step': 4}]
        second = [{'step': 2, 'metric': .2}, {'step': 3, 'metric': .4}, {'step': 4, 'metric': .5}]
        self.assertEqual(shared_rows(first, second, 'metric', 3), [(3, .3, .4)])
        self.assertEqual(shared_rows(first, second, 'metric', 2), [])

    def test_duplicate_steps_fail_closed(self):
        rows = [{'step': 1, 'metric': .1}, {'step': 1, 'metric': .2}]
        with self.assertRaises(AssertionError):
            shared_rows(rows, [], 'metric', 1)


if __name__ == '__main__':
    unittest.main()
