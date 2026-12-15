"""现成 bias 行为与离线评估边界的定向测试。"""

import unittest
from collections import Counter
from types import SimpleNamespace

from bias_sim import load_context, simulate_record


class ExistingBiasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = load_context()

    def test_exact_rendering_and_mutually_exclusive_text(self):
        state = self.context.ContextPrompt("bias", max_history=2)
        state.observe("we discuss aspirin")
        self.assertEqual(state.terms, ("aspirin", "discuss"))
        self.assertEqual(state.prompt, "Pay extra attention to the following phrases/words: *aspirin*, *discuss*.")
        self.assertEqual(state.history, "")

    def test_capitalized_phrase_is_not_also_unigrams(self):
        state = self.context.ContextPrompt("bias")
        state.observe("Alpha Beta Gamma Delta")
        self.assertEqual(state.terms, ("Delta", "Alpha Beta Gamma"))
        self.assertNotIn("Beta", state.terms)

    def test_numbers_and_fillers_are_filtered(self):
        state = self.context.ContextPrompt("bias")
        state.observe("uh 123 aspirin 456 um")
        self.assertEqual(state.terms, ("aspirin",))

    def test_recent_surface_wins_after_normalized_dedup(self):
        state = self.context.ContextPrompt("bias", max_history=4)
        state.observe("aspirin")
        state.observe("ASPIRIN")
        self.assertEqual(state.terms, ("ASPIRIN",))

    def test_empty_response_expires_history(self):
        state = self.context.ContextPrompt("bias", max_history=2)
        state.observe("aspirin")
        state.observe("")
        self.assertEqual(state.terms, ("aspirin",))
        state.observe("")
        self.assertEqual(state.terms, ())
        self.assertEqual(state.prompt, "")

    def test_term_cap_is_recent_first(self):
        state = self.context.ContextPrompt("bias", max_history=1000, max_terms=2)
        state.observe("aspirin ibuprofen statin")
        self.assertEqual(state.terms, ("statin", "ibuprofen"))
        state.observe("metformin")
        self.assertEqual(state.terms, ("metformin", "statin"))

    def test_no_title_alias_expansion(self):
        state = self.context.ContextPrompt("bias")
        state.observe("Dr Neinstein")
        self.assertEqual(state.terms, ("Dr Neinstein",))
        self.assertNotIn("doctor neinstein", [term.lower() for term in state.terms])

    def test_direct_bias_terms_agree_with_observe(self):
        state = self.context.ContextPrompt("bias")
        text = "aspirin and Alpha Beta 123 uh"
        terms = list(self.context._bias_terms(text, state.excluded_words, state.filter_numbers))
        state.observe(text)
        self.assertEqual(state.terms, tuple(reversed(terms)))

    def test_tokenizer_matches_transformers(self):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer

        path = "/tmp/hotword-route-20261215/tokenizer"
        fast = Tokenizer.from_file(path + "/tokenizer.json")
        official = AutoTokenizer.from_pretrained(path, local_files_only=True)
        prompts = ["", "Keywords: Dr. Neinstein, Covid-19", "Pay extra attention to the following phrases/words: *Alpha Beta*, *aspirin*."]
        for prompt in prompts:
            self.assertEqual(fast.encode(prompt, add_special_tokens=False).ids, official.encode(prompt, add_special_tokens=False))

    def test_simulation_excludes_current_and_expires_exact_window(self):
        raw = ["aspirin", "statin", "", ""]
        events = [dict(segment=segment, error=True, reference="aspirin", entity_index=segment, supports={"全部历史-oracle": segment > 0, "全部历史-oracle-宽松": segment > 0, "全部历史-generated": segment > 0}) for segment in range(4)]
        parts = [Counter({"aspirin": 1}), Counter({"statin": 1}), Counter(), Counter()]
        record = dict(raw=raw, reference=["aspirin", "statin"], hypotheses=[["aspirin"], ["statin"], [], []], extracted={"R2": parts, "R4": parts}, events=events, errors=4, denominator=4, id="边界测试", dataset="v3/medical")
        mapping = {"aspirin": ("aspirin",), "statin": ("statin",)}
        tokenizer = SimpleNamespace(encode=lambda prompt, **kwargs: SimpleNamespace(ids=prompt.split()))
        totals, maxima, hits, examples = simulate_record(record, "eer", self.context, mapping, mapping, set(), tokenizer)
        selected = {item["segment"] for item in hits if item["setting"] == "bias-H2-T-1"}
        self.assertEqual(selected, {1, 2})
        self.assertEqual(totals["bias-H1000-T-1"]["fixed_strict"], 3)
        self.assertEqual(totals["bias-H2-T-1"]["prompts"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
