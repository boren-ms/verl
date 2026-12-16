"""过滤逻辑和无未来信息接口的最小回归测试。"""

import unittest
from collections import Counter, defaultdict
from unittest.mock import patch

from filters import components, count_ngrams, majority, near_phrase, phrase_count, select_all, soundex


class FilterTests(unittest.TestCase):
    def test_word_selector_words_only_and_recency(self):
        from recipe.phimm.agentic import hotword_rules as rules

        with patch.object(rules, "zipf", lambda word: 3.8):
            rules.word_candidates.cache_clear()
            rules.extract.cache_clear()
            selector = rules.RuleSelector("r4w40", 1000)
            selector.observe("Dr. Carol's iron-lung uh um the 123 twelve")
            selector.observe("Doctor Carol")
            entries = selector.entries()
        self.assertEqual(entries[0].key, "carol")
        keys = {entry.key for entry in entries}
        self.assertTrue({"dr", "doctor", "carol", "carol's", "iron", "lung"} <= keys)
        self.assertFalse(keys & {"uh", "um", "the", "123", "twelve"})
        self.assertTrue(all(" " not in form and "-" not in form for entry in entries for form in entry.forms))
        rules.word_candidates.cache_clear()
        rules.extract.cache_clear()

    def test_word_threshold_and_coverage(self):
        from word_coverage import coverage

        from recipe.phimm.agentic import hotword_rules as rules

        with (
            patch.object(rules, "zipf", lambda word: 4.2),
            patch.object(rules, "candidates", lambda text, rule: Counter()),
        ):
            rules.word_candidates.cache_clear()
            self.assertNotIn("diagnosis", rules.word_candidates("diagnosis", 4.0))
            self.assertIn("diagnosis", rules.word_candidates("diagnosis", 4.5))
        self.assertTrue(coverage("bank of america", {"bank", "america"}))
        self.assertFalse(coverage("bank of america", {"bank"}))
        self.assertTrue(coverage("bank of america", {"bank"}, relaxed=True))
        self.assertFalse(coverage("matt", {"matthew"}, relaxed=True))
        rules.word_candidates.cache_clear()

    def test_r6_word_source(self):
        from recipe.phimm.agentic import hotword_rules as rules

        with (
            patch.object(rules, "extract", lambda text, rule: {"R6": Counter({"iron lung": 1})}),
            patch.object(rules, "zipf", lambda word: 6.0),
        ):
            rules.word_candidates.cache_clear()
            selected = rules.word_candidates("iron lung", 4.0, "r6")
        self.assertEqual(set(selected), {"iron", "lung"})
        rules.word_candidates.cache_clear()

    def test_r4plus_general_rules(self):
        from recipe.phimm.agentic import hotword_rules as rules

        text = "iron lung diagnosis patients Bank of America bank of america red blood cell"
        tags = ["NN", "NN", "NN", "NNS", "NNP", "IN", "NNP", "NN", "IN", "NN", "JJ", "NN", "NN"]
        with (
            patch.object(rules.nltk, "pos_tag", lambda words: list(zip(words, tags, strict=True))),
            patch.object(rules, "noun_lexicon", lambda: {"diagnosis", "patients"}),
            patch.object(rules, "zipf", lambda word: {"diagnosis": 4.2, "patients": 5.0}.get(word, 6.0)),
            patch.object(rules, "candidates", lambda text, rule: Counter()),
        ):
            rules.extract.cache_clear()
            selected = rules.extract(text, "r4p1")
        self.assertIn("iron lung", selected["R4P1"])
        self.assertIn("bank of america", selected["R4P1"])
        self.assertNotIn("diagnosis", selected["R4P2"])
        self.assertIn("diagnosis", selected["R4P3"])
        self.assertNotIn("patients", selected["R4P3"])
        self.assertNotIn("red blood cell", selected["R4P1"])
        self.assertIn("red blood cell", selected["R4P3"])
        self.assertEqual(selected["R4"], Counter())
        rules.extract.cache_clear()

    def test_r4plus_lowercase_link_rejected(self):
        from recipe.phimm.agentic import hotword_rules as rules

        with (
            patch.object(rules.nltk, "pos_tag", lambda words: list(zip(words, ["NN", "IN", "NN"], strict=True))),
            patch.object(rules, "noun_lexicon", lambda: set()),
            patch.object(rules, "candidates", lambda text, rule: Counter()),
        ):
            rules.extract.cache_clear()
            selected = rules.extract("bank of america", "r4p1")
        self.assertNotIn("bank of america", selected["R4P1"])
        self.assertIn("bank of america", selected["R6"])
        rules.extract.cache_clear()

    def test_strict_phrase(self):
        self.assertEqual(phrase_count("bank of america", "bank of america bank".split()), 1)
        self.assertEqual(phrase_count("matt", ["matthew"]), 0)

    def test_ngram_no_cross_segments(self):
        self.assertFalse(count_ngrams(["bank"], {"bank america"}, [2]))
        self.assertFalse(count_ngrams(["america"], {"bank america"}, [2]))

    def test_soundex(self):
        self.assertEqual(soundex("Robert"), soundex("Rupert"))
        self.assertEqual(soundex("123"), "")

    def test_spelling_distance(self):
        self.assertTrue(near_phrase("carol", "carl"))
        self.assertFalse(near_phrase("doctor matt", "matt"))
        self.assertFalse(near_phrase("ai", "it"))

    def test_induced_components(self):
        graph = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}}
        self.assertEqual(components(["a", "c"], graph), [{"a"}, {"c"}])

    def test_vote_tie_and_zero(self):
        self.assertFalse(majority({"carol", "carl"}, Counter(carol=2, carl=2)))
        self.assertFalse(majority({"carol"}, Counter()))
        self.assertEqual(majority({"carol", "carl"}, Counter(carol=3, carl=2)), {"carol"})

    def test_alias_removal(self):
        selected, _ = select_all(
            [["Carol\u0027s", "carol"]],
            [["carol\u0027s", "carol"]],
            defaultdict(set),
            Counter({"carol": 4}),
            Counter({"carol": 15}),
            ["carol"],
        )
        self.assertEqual(selected["F4"], [["Carol\u0027s"]])
        self.assertEqual(selected["F3k4"], [["Carol\u0027s", "carol"]])

    def test_conflict_and_majority(self):
        selected, _ = select_all(
            [["Carol"], ["Carl"]],
            [["carol"], ["carl"]],
            {"carol": {"carl"}, "carl": {"carol"}},
            Counter(carol=3, carl=1),
            Counter(carol=3, carl=1),
            ["carol"],
        )
        self.assertFalse(selected["F1"])
        self.assertEqual(selected["F2"], [["Carol"]])
        self.assertEqual(selected["F3k2"], [["Carol"]])
        self.assertFalse(selected["F3k3"])

    def test_current_only_does_not_vote(self):
        selected, _ = select_all([["Carol"]], [["carol"]], defaultdict(set), Counter(), Counter(), ["carol"])
        self.assertFalse(selected["F3k2"])
        self.assertEqual(selected["F5"], [["Carol"]])


if __name__ == "__main__":
    unittest.main()
