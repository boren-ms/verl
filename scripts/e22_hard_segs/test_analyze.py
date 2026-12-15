import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from scripts.e22_hard_segs.analyze import analyze, identities, select
from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.agentic.scoring import score_response


class AnalysisTests(unittest.TestCase):
    def test_registered_score_dispatch(self):
        config = OmegaConf.load(Path(__file__).with_name("eval.yaml"))
        row = {"data_source": "e22_hard", "reward_model": {"ground_truth": "hello world"},
               "extra_info": {"id": "test", "session_id": "recording", "source": "apptek"}}
        result = score_response(config, row, ["hello world"])
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["segment_id"], "test")

    def candidate(self):
        return {"id": "segment", "source": "apptek", "session_id": "recording",
                "audio_length": 20, "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa"}

    def outputs(self, count=16):
        candidate = self.candidate()
        result = []
        for index in range(count):
            hypothesis = " ".join(candidate["text"].split()[:7 if index % 2 else 9])
            score = measure_openasr_en_wer(hypothesis, candidate["text"])
            result.append({"segment_id": "segment", "uid": str(index),
                           "asr_detail": json.dumps({"segment_outputs": [hypothesis]}), **score})
        return result

    def test_rollout_statistics_and_fail_closed(self):
        candidates = {"segment": self.candidate()}
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        record = analyze(candidates, self.outputs(), tokenizer, set())[0]
        self.assertTrue(record["eligible"])
        self.assertAlmostEqual(record["mean"], .2)
        self.assertAlmostEqual(record["variance"], .16 / 15)
        record = analyze(candidates, self.outputs(15), tokenizer, set())[0]
        self.assertFalse(record["valid"])
        record = analyze(candidates, self.outputs(), tokenizer, {"recording"})[0]
        self.assertIn("direct_test_identity_overlap", record["reasons"])

    def test_empty_output_is_scored(self):
        outputs = self.outputs()
        outputs[0].update(asr_detail=json.dumps({"segment_outputs": [""]}), n_err=10, n_ref=10, wer=1.0)
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        record = analyze({"segment": self.candidate()}, outputs, tokenizer, set())[0]
        self.assertTrue(record["valid"])
        self.assertEqual(record["empty_outputs"], 1)

    def test_caps_and_stable_order(self):
        records = [{"id": f"segment-{index:04}", "session_id": "session", "duration": 60,
                    "variance": .02, "mean": .2, "eligible": True} for index in range(32)]
        chosen, rejected = select(list(reversed(records)))
        self.assertEqual(len(chosen), 30)
        self.assertEqual(chosen[0]["id"], "segment-0000")
        self.assertEqual(rejected["session_cap"], 2)
        for index, record in enumerate(records):
            record.update(session_id=str(index), duration=600)
        chosen, rejected = select(records)
        self.assertEqual(sum(record["duration"] for record in chosen), 18000)
        self.assertEqual(rejected["duration_cap"], 2)

    def test_audio_identity_canonicalization(self):
        self.assertEqual(identities({"audio_path": ["az://bucket/audio.wav#10:20"]}), {"az://bucket/audio.wav"})


if __name__ == "__main__":
    unittest.main()
