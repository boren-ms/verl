"""覆盖定义和转移计数的 CPU 回归检查。"""

import unittest

from diagnose import bucket, contained, entries, transitions
from extend_evidence import match_summary, reference_annotations


class DiagnosisTests(unittest.TestCase):
    def test_reference_supports_ne_and_pname(self):
        self.assertEqual(
            reference_annotations("<NE:name>Doctor Rogers</NE> meets <PName> Aaron </PName>"),
            [("NE:name", "Doctor Rogers"), ("PName", "Aaron")],
        )

    def test_aliases_keep_one_position(self):
        value = "Pay extra attention to the following phrases/words: *OpenAI* / *Open AI*, *Kraft Foods*."
        self.assertEqual(entries(value), [["OpenAI", "Open AI"], ["Kraft Foods"]])

    def test_commas_inside_terms(self):
        self.assertEqual(entries("*Acme, Inc.*, *Jane*"), [["Acme, Inc."], ["Jane"]])

    def test_phrase_not_subword(self):
        self.assertEqual(contained("kraft", ["kraft", "heinz"]), 1)
        self.assertEqual(contained("kraft", ["kraftwerk"]), 0)
        self.assertEqual(contained("kraft foods", ["kraft", "foods", "kraft", "foods"]), 2)

    def test_no_cross_entry_phrase(self):
        self.assertFalse(any(contained("kraft foods", term.split()) for term in ("kraft", "foods")))

    def test_zero_and_unknown_buckets(self):
        self.assertEqual(bucket(None, [1, 2]), "未知")
        self.assertEqual(bucket(0, [0, 1, 2]), "0–0")
        self.assertEqual(bucket(3, [0, 1, 2]), ">2")

    def test_transitions_balance(self):
        events = [
            dict(A_error=True, B_error=False),
            dict(A_error=False, B_error=True),
            dict(A_error=True, B_error=True),
        ]
        result = transitions(events)
        self.assertEqual(result["A_errors"], 2)
        self.assertEqual(result["B_errors"], result["A_errors"] - result["fixed"] + result["new"])

    def test_lure_has_priority_and_h2_is_only_candidate(self):
        shared = dict(
            A_error=False,
            B_error=True,
            strict=True,
            lure=True,
            history_h2=True,
            failure_kind="其他拼写",
            recording="example",
            reference="name",
        )
        result = match_summary([shared], "strict")
        self.assertEqual(result["transitions"]["抄错词候选"], 1)
        self.assertEqual(result["transitions"]["有正确词仍新增错"], 0)


if __name__ == "__main__":
    unittest.main()
