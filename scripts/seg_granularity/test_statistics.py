import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from core import FA_DEFINITION
from identity import canonical_digest, file_digest, group_identity
from run import attach_text, digest, text_scores, transform
from summarize import decision, load_groups, paired_bootstrap


class TransformTests(unittest.TestCase):
    def test_out_of_bounds_alignment_keeps_original_and_continues(self):
        segments = [
            dict(start=0, end=5, speaker="one", text="first"),
            dict(start=10, end=15, speaker="two", text="next"),
        ]
        session = dict(audio="unused.wav", hypothesis=segments, transcript=dict(segments=segments))
        e0 = types.SimpleNamespace(
            Audio=lambda path: object(),
            text_units=lambda text, language: text.split(),
            fa_pieces=lambda times, units, gap, start, end: (times, units),
            pad_pieces=lambda pieces, padding, start, end: pieces,
        )

        class Romanizer:
            @staticmethod
            def romanize_string(text):
                return text

        romanizer = Romanizer()
        for variant in ("U-align", "U-align-E0"):
            with self.subTest(variant=variant):
                aligner = types.SimpleNamespace(
                    align=lambda audio, start, end, units: [(8, 9)] if start == 0 else [(11, 12)]
                )
                activity, audit = transform(session, variant, e0, aligner, romanizer)
                self.assertEqual(activity, [dict(start=0, end=5, speaker="one"), dict(start=11, end=12, speaker="two")])
                self.assertEqual(audit["attempts"], 2)
                self.assertEqual(audit["successes"], 1)
                self.assertEqual(audit["aligned_audio_seconds"], 5)
                self.assertEqual(audit["fallback"], {"ValueError": 1})


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {}
        self.treatment = {}
        for repeat in ("r1", "r2"):
            for session in ("first", "second"):
                key = (repeat, "en", session)
                record = dict(
                    reference=10,
                    miss=1,
                    FA=1,
                    conf=0,
                    transcript_sha256="unchanged",
                    cp=dict(numerator=1, denominator=10),
                )
                self.baseline[key] = record
                self.treatment[key] = dict(record, FA=0.5)

    def test_clusters_repeats_and_reproduces_constant_effect(self):
        result = paired_bootstrap(self.baseline, self.treatment)
        self.assertEqual(result["sessions"], 2)
        self.assertEqual(result["requests"], 4)
        self.assertEqual(result["gain"], 25)
        self.assertEqual(result["gain_CI"], [25, 25])
        self.assertEqual(result["miss_delta"], 0)

    def test_rejects_missing_session(self):
        self.treatment.pop(next(iter(self.treatment)))
        with self.assertRaises(ValueError):
            paired_bootstrap(self.baseline, self.treatment)

    def test_rejects_changed_cp(self):
        key = next(iter(self.treatment))
        self.treatment[key] = copy.deepcopy(self.treatment[key])
        self.treatment[key]["cp"]["numerator"] = 2
        with self.assertRaises(ValueError):
            paired_bootstrap(self.baseline, self.treatment)

    def test_rejects_missing_cp_on_both_sides(self):
        key = next(iter(self.treatment))
        self.baseline[key]["cp"] = None
        self.treatment[key]["cp"] = None
        with self.assertRaises(ValueError):
            paired_bootstrap(self.baseline, self.treatment)

    def test_missing_english_control_blocks_decision(self):
        self.assertIn("待定", decision([], ["DAIS-2/M0/en/U-align-E0"]))

    def test_rejects_changed_transcript(self):
        self.treatment[next(iter(self.treatment))]["transcript_sha256"] = "changed"
        with self.assertRaises(ValueError):
            paired_bootstrap(self.baseline, self.treatment)

    def test_rejects_changed_denominator(self):
        self.treatment[next(iter(self.treatment))]["reference"] = 11
        with self.assertRaises(ValueError):
            paired_bootstrap(self.baseline, self.treatment)

    def test_stable_association_of_duplicate_timestamps(self):
        activity = [dict(start=0, end=1, speaker="one"), dict(start=0, end=1, speaker="one")]
        text = [dict(start=0, end=1, speaker="one", text="first"), dict(start=0, end=1, speaker="one", text="second")]
        self.assertEqual([item["text"] for item in attach_text(activity, text)], ["first", "second"])

    def test_digest_distinguishes_speaker_and_text_order(self):
        self.assertNotEqual(digest(["first", "second"]), digest(["second", "first"]))


class IdentityTests(unittest.TestCase):
    def test_cross_variant_input_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / "output" / "DAIS-2" / "M0" / "r1" / "en" / variant / "summary.json" for variant in ("A", "U-VAD")
            ]
            for path in paths:
                path.parent.mkdir(parents=True)
                value = dict(
                    dataset="DAIS-2",
                    model="M0",
                    repeat="r1",
                    language="en",
                    variant=path.parent.name,
                    implementation_version="20261218-v3",
                    FA_definition=FA_DEFINITION,
                    run_fingerprint="same-runtime",
                    cp_invariant=True,
                    input_fingerprint="same-input",
                )
                value["result_fingerprint"] = canonical_digest([value["input_fingerprint"], value["variant"]])
                path.write_text(json.dumps(value))
            self.assertEqual(len(load_groups(root)), 2)
            value = json.loads(paths[1].read_text())
            value["input_fingerprint"] = "different-input-with-same-text"
            value["result_fingerprint"] = canonical_digest([value["input_fingerprint"], value["variant"]])
            paths[1].write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "Cross-variant input identity mismatch"):
                load_groups(root)

    def test_rejects_incorrect_result_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "output" / "DAIS-2" / "M0" / "r1" / "en" / "A" / "summary.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    dict(
                        dataset="DAIS-2",
                        model="M0",
                        repeat="r1",
                        language="en",
                        variant="A",
                        implementation_version="20261218-v3",
                        FA_definition=FA_DEFINITION,
                        run_fingerprint="runtime",
                        input_fingerprint="input",
                        result_fingerprint="wrong",
                        cp_invariant=True,
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "Invalid input/result identity"):
                load_groups(root)

    def test_group_binds_audio_and_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"first immutable audio")
            group = dict(run_fingerprint="first-runtime", sessions=[dict(id="one", audio=str(audio))])
            first = group_identity(group)
            group["run_fingerprint"] = "second-runtime"
            self.assertNotEqual(first, group_identity(group))
            group["run_fingerprint"] = "first-runtime"
            audio.write_bytes(b"second immutable audio")
            file_digest.cache_clear()
            self.assertNotEqual(first, group_identity(group))

    def test_rejects_old_or_mixed_runtime_summaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / "output" / "DAIS-2" / "M0" / "r1" / "en" / variant / "summary.json" for variant in ("A", "U-VAD")
            ]
            for path in paths:
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(dataset="DAIS-2", model="M0", variant=path.parent.name)))
            with self.assertRaises(ValueError):
                load_groups(root)
            for index, path in enumerate(paths):
                value = json.loads(path.read_text())
                value.update(
                    implementation_version="20261218-v2",
                    run_fingerprint=str(index),
                    result_fingerprint="verified",
                    cp_invariant=True,
                )
                path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                load_groups(root)


class FADefinitionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "output" / "DAIS-2" / "M0" / "r1" / "en" / "A" / "summary.json"
        self.path.parent.mkdir(parents=True)
        self.value = dict(
            dataset="DAIS-2",
            model="M0",
            repeat="r1",
            language="en",
            variant="A",
            implementation_version="20261218-v3",
            FA_definition=FA_DEFINITION,
            run_fingerprint="runtime",
            input_fingerprint="input",
            result_fingerprint=canonical_digest(["input", "A"]),
            cp_invariant=True,
            records=[dict(FA_definition=FA_DEFINITION, FA_breakdown=dict(interior=0, edge=0.8, other=0))],
        )

    def test_accepts_versioned_hypothesis_definition(self):
        self.path.write_text(json.dumps(self.value))
        loaded = load_groups(self.root)[("DAIS-2", "M0", "A")][0]
        self.assertEqual(loaded["FA_definition"], FA_DEFINITION)
        self.assertEqual(loaded["records"][0]["FA_breakdown"]["edge"], 0.8)

    def test_rejects_legacy_proxy_even_with_new_label(self):
        self.value["implementation_version"] = "20261218-v2"
        self.value["records"][0]["FA_breakdown"] = dict(interior=0.8, edge=0, other=0)
        self.path.write_text(json.dumps(self.value))
        with self.assertRaisesRegex(ValueError, "Unverified result generation"):
            load_groups(self.root)

    def test_rejects_missing_or_mixed_fa_definition(self):
        for location in (self.value, self.value["records"][0]):
            for definition in (None, "reference-proxy-v1"):
                with self.subTest(location="summary" if location is self.value else "record", definition=definition):
                    location["FA_definition"] = definition
                    self.path.write_text(json.dumps(self.value))
                    with self.assertRaisesRegex(ValueError, "Unverified FA definition"):
                        load_groups(self.root)
            location["FA_definition"] = FA_DEFINITION


class OfficialCpTests(unittest.TestCase):
    def setUp(self):
        self.reason = "official score_sample omits cp text for fewer than two nonempty reference speakers"
        self.session = dict(
            id="one",
            transcript=dict(text_by_speaker={"one": "text"}),
            metadata=dict(text_by_speaker={"one": "text"}),
            cached=dict(metrics={}),
        )
        self.group = dict(
            dataset="DAIS-2", model="M0", repeat="r1", language="tl", run_fingerprint="runtime", sessions=[self.session]
        )
        actual = dict(
            numerator=1, denominator=2, reference_normalized={"one": "text"}, hypothesis_normalized={"one": "text"}
        )
        self.modules = {
            "dai_asr_i18n.evaluation.hypotheses": types.SimpleNamespace(hypothesis_text_by_speaker=lambda value: value),
            "dai_asr_i18n.evaluation.model_text": types.SimpleNamespace(
                clean_model_segments=lambda value, language: value
            ),
            "dai_asr_i18n.scoring": types.SimpleNamespace(
                score_speakers=lambda *args, **kwargs: types.SimpleNamespace(to_dict=lambda: actual)
            ),
        }

    def score(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", self.modules):
            return text_scores(self.group, Path(directory))

    def test_unexplained_missing_cp_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing mandatory official cp"):
            self.score()

    def test_known_official_exclusion_keeps_supplemental_guard(self):
        self.session["cached"]["unavailable"] = dict(cp_text=self.reason)
        result = self.score()["one"]
        self.assertFalse(result["official_included"])
        self.assertEqual((result["numerator"], result["denominator"]), (1, 2))
        self.assertTrue(result["input_sha256"])

    def test_exclusion_reason_cannot_override_reference_eligibility(self):
        self.session["metadata"]["text_by_speaker"]["two"] = "other"
        self.session["cached"]["unavailable"] = dict(cp_text=self.reason)
        with self.assertRaisesRegex(ValueError, "Missing mandatory official cp"):
            self.score()


if __name__ == "__main__":
    unittest.main()
