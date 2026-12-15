import unittest
from unittest.mock import patch

from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from scripts.e22_hard_segs.bridge_audit import NORMALIZE, PRESERVE, corpus_counts, insertion_audit, reference_key, word_categories
from scripts.e22_hard_segs.dual_bridge import paired_result
from scripts.e22_hard_segs.frozen_scorer import measure_frozen_wer, provenance
from scripts.e22_hard_segs.diagnose_identity import differences, without_nulls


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

    def test_reference_fingerprint_excludes_generated_output(self):
        info = {"data_source": "earnings22", "audio_path": ["recording.wav"], "prompt": "transcribe",
                "reward_model": {"ground_truth": "hello"}, "extra_info": {"id": "recording"},
                "asr_segments": [{"audio_path": "recording.wav"}], "segment_outputs": ["hello"]}
        original = reference_key(info)
        info["segment_outputs"] = ["world"]
        self.assertEqual(original, reference_key(info))
        info["reward_model"] = {"ground_truth": "world"}
        self.assertNotEqual(original, reference_key(info))

    def test_null_stored_decomposition_is_missing_evidence(self):
        row = {"n_err": 0, "n_ref": 1, "n_sub": None, "n_del": None, "n_ins": None,
               "asr_detail": {"reward_model": {"ground_truth": "hello"}, "segment_outputs": ["hello"]}}
        with patch("scripts.e22_hard_segs.bridge_audit.get_hyp_text", return_value="hello"):
            result = corpus_counts({"recording": row}, workers=1)
        self.assertIsNone(result["stored_dsi"])
        self.assertEqual(result["stored_dsi_rows"], 0)
        self.assertEqual(result["rescored_dsi"]["n_err"], 0)

    def test_scorer_reference_count_change_is_reported(self):
        row = {"n_err": 1, "n_ref": 2,
               "asr_detail": {"reward_model": {"ground_truth": "hello"}, "segment_outputs": ["hello"]}}
        with patch("scripts.e22_hard_segs.bridge_audit.get_hyp_text", return_value="hello"):
            result = corpus_counts({"recording": row}, workers=1)
        self.assertEqual(result["official"]["n_ref"], 2)
        self.assertEqual(result["rescored_dsi"]["n_ref"], 1)
        self.assertEqual(result["rescoring_reference_count_mismatch_rows"], 1)

    def test_two_process_counts_match_serial_counts(self):
        row = {"n_err": 1, "n_ref": 1,
               "asr_detail": {"reward_model": {"ground_truth": "hello"}, "segment_outputs": [""]}}
        population = {str(index): row for index in range(4)}
        serial = corpus_counts(population, workers=1)
        self.assertEqual(serial, corpus_counts(population, workers=2))
        self.assertEqual(serial["rescored_dsi"]["n_del"], 4)

    def test_frozen_e7_reference_and_decomposition(self):
        result = measure_frozen_wer("hello", "um hello world")
        self.assertEqual(result, {"n_err": 1, "n_ref": 2, "n_sub": 0, "n_del": 1, "n_ins": 0})
        self.assertEqual(len(provenance()["source_sha256"]), 3)
        self.assertTrue(all(len(value) == 64 for value in provenance()["source_sha256"].values()))

    def test_frozen_parallel_counts_match_serial(self):
        row = {"n_err": 1, "n_ref": 2,
               "asr_detail": {"reward_model": {"ground_truth": "hello world"}, "segment_outputs": [""]}}
        population = {str(index): row for index in range(4)}
        self.assertEqual(corpus_counts(population, workers=1, scorer="e7"),
                         corpus_counts(population, workers=2, scorer="e7"))

    def test_paired_bridge_uses_rescored_counts_not_saved_counts(self):
        counts = {"rescored_parent_errors": [1, 2], "rescored_parent_references": [10, 20],
                  "rescored_wer": .1, "rescored_dsi": {"n_err": 3, "n_ref": 30}, "official_wer": .9}
        result = paired_result(counts, counts)
        self.assertEqual(result["relative_gain"], 0)
        self.assertEqual(result["relative_gain_ci95"], [0, 0])

    def test_identity_null_schema_is_not_a_reference_change(self):
        first = {"text": "hello", "extra_info": {"lattice": None, "index": 0, "flag": False}}
        second = {"text": "hello", "extra_info": {"index": 0, "flag": False}}
        self.assertEqual(without_nulls(first), without_nulls(second))
        self.assertEqual(differences(first, second)[0]["path"], ".extra_info.lattice.__presence__")
        second["text"] = "world"
        self.assertNotEqual(without_nulls(first), without_nulls(second))


if __name__ == "__main__":
    unittest.main()
