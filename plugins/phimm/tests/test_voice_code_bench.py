# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verify canonical bucket definitions, acoustic references and keyword coverage."""

import argparse
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from recipe.phimm.reward.asr_eval import (
    measure_basic_wer,
    openasr_canonical_basic_eval,
    openasr_en_eval,
)
from recipe.phimm.tools.voice_code_bench import (
    acoustic_reference_row,
    display_keyword_counts,
    entity_buckets,
    resample_16k_pcm16,
    score,
)

CANONICAL = "Call 212-555-0100 now."
ACOUSTIC = "Call two one two five five five zero one zero zero now."
ENTITY = {
    "type": "phone_number",
    "acoustic": "two one two five five five zero one zero zero",
    "canonical": "212-555-0100",
    "buckets": ["contains_digits"],
}


@pytest.mark.parametrize(
    "kind,value,expected",
    [
        ("product_code", "SKU-OLV-4832", ["contains_digits", "alnum"]),
        ("phone_number", "212-555-0100", ["contains_digits"]),
        ("command", "--dry-run", []),
        ("url", "https://abc1234.test", ["contains_digits"]),
        ("identifier", "ABC123", ["contains_digits"]),
    ],
)
def test_entity_buckets(kind, value, expected):
    assert entity_buckets({"type": kind, "canonical": value}) == expected


def test_display_keyword_includes_sentence_final_punctuation():
    result = display_keyword_counts("Call 212-555-0100.", "Call 212-555-0100.", ["212-555-0100"])
    assert result == {"kw_nerr": 0, "kw_nref": 1}
    changed = display_keyword_counts("Call 212-555-0100.", "Call 212-555-0101.", ["212-555-0100"])
    assert changed == {"kw_nerr": 1, "kw_nref": 1}


def canonical_row():
    info = {"id": "r1", "entities": [ENTITY], "acoustic": ACOUSTIC}
    return {
        "id": "r1",
        "text": CANONICAL,
        "keywords": ["212-555-0100"],
        "acoustic": ACOUSTIC,
        "entities": [ENTITY],
        "n_segments": 1,
        "extra_info": info,
    }


def test_acoustic_reference_row_matches_moe_reference():
    row = acoustic_reference_row(canonical_row())
    assert row["text"] == ACOUSTIC
    assert row["keywords"] == [ENTITY["acoustic"]]
    assert row["canonical"] == row["extra_info"]["canonical"] == CANONICAL
    assert row["reference"] == row["extra_info"]["reference"] == "acoustic"
    assert acoustic_reference_row(row) == row


def test_score_reports_acoustic_main_and_canonical_diagnostics(tmp_path):
    row = acoustic_reference_row(canonical_row())
    manifest, results, output = tmp_path / "m.jsonl", tmp_path / "r.jsonl", tmp_path / "score.json"
    manifest.write_text(json.dumps(row) + "\n")
    detail = {"extra_info": {"id": "r1"}, "segment_outputs": ["x"]}
    hypothesis = ACOUSTIC
    results.write_text(json.dumps({"asr_detail": detail, "output": hypothesis, "gts": ACOUSTIC}) + "\n")
    score(argparse.Namespace(manifest=str(manifest), results=str(results), output=output))
    counts = json.loads(output.read_text())["all"]
    # Spoken digits are correct against the acoustic reference only.
    assert counts["n_err"] == counts["acoustic_n_err"] == counts["kw_nerr"] == 0
    assert counts["n_ref"] == counts["acoustic_n_ref"] == 3 and counts["kw_nref"] == 1
    assert counts["canonical_n_err"] > 0 and counts["canonical_kw_nerr"] > 0
    assert counts["display_kw_nerr"] == counts["display_kw_nref"] == 1
    assert counts["normalized_matched_entities"] == 1
    assert counts["canonical_basic_n_ref"] == 5
    assert counts["canonical_basic_n_err"] == 10
    assert counts["canonical_basic_kw_nref"] == 3
    assert counts["canonical_basic_kw_nerr"] == 3
    for group in ("all", "type/phone_number", "bucket/contains_digits"):
        grouped = json.loads(output.read_text())[group]
        assert grouped["canonical_basic_wer"] == 2
        assert grouped["canonical_basic_kw_wer"] == 1


@pytest.mark.parametrize("hypothesis", ["call SKU-OLV-4832", "Call SKU-OLV-4832,", "Call SKU-OLV-4832."])
def test_basic_ignores_case_and_attached_punctuation(hypothesis):
    reference = "Call SKU-OLV-4832"
    kwargs = {"extra_info": {"keywords": ["Call", "SKU-OLV-4832"]}}
    basic = openasr_canonical_basic_eval(hypothesis, reference, **kwargs)
    acoustic = openasr_en_eval(hypothesis, reference, **kwargs)
    assert (basic["n_err"], basic["n_ref"], basic["nb_err"], basic["nb_ref"]) == (0, 4, 0, 4)
    assert basic["wer"] == 0
    assert acoustic["n_err"] == acoustic["nb_err"] == 0


def test_basic_does_not_merge_compounds_or_ignore_empty_references():
    assert measure_basic_wer("cashflow", "cash flow")["n_err"] == 2
    assert measure_basic_wer("word", "")["n_ins"] == 1
    assert measure_basic_wer("", "word")["n_del"] == 1
    assert measure_basic_wer("  Call\tSKU-OLV-4832\n", "Call SKU-OLV-4832")["wer"] == 0


def test_basic_keyword_matching_normalizes_reference_hypothesis_and_keywords():
    result = openasr_canonical_basic_eval(
        "Call SKU-OLV-4832,", "Call SKU-OLV-4832,", extra_info={"keywords": ["SKU-OLV-4832"]}
    )
    assert result["n_err"] == 0
    assert result["nb_ref"] == 3 and result["nb_err"] == 0


@pytest.mark.parametrize("text,tokens", [("SKU-OLV-4832", ["sku", "olv", "4832"]), ("$214.77", ["214", "77"])])
def test_basic_removes_symbols_and_splits_numbers(text, tokens):
    from recipe.phimm.utils.tn import TN_DICT

    assert TN_DICT["basic"](text).split() == tokens
    result = openasr_canonical_basic_eval(" ".join(tokens), text, extra_info={"keywords": [text]})
    assert result["n_err"] == result["nb_err"] == 0
    assert result["n_ref"] == result["nb_ref"] == len(tokens)


def test_basic_does_not_rewrite_spelled_acoustic_symbols():
    result = openasr_canonical_basic_eval(
        "S K U dash O L V dash four eight three two", "SKU-OLV-4832", extra_info={"keywords": ["SKU-OLV-4832"]}
    )
    assert result["n_err"] > 0 and result["nb_err"] > 0


def test_canonical_data_reuses_audio_and_prompts():
    from datasets import Dataset

    from recipe.phimm.data.dataset import augment

    config_dir = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config"
    acoustic_config = OmegaConf.load(config_dir / "data/val_data/openasr/voice_code_bench.yaml")[0]
    canonical_config = OmegaConf.load(config_dir / "data/val_data/openasr/voice_code_bench_canonical_basic.yaml")[0]
    assert canonical_config.jsonl_paths == acoustic_config.jsonl_paths
    assert canonical_config.add_task_info == acoustic_config.add_task_info
    row = {**acoustic_reference_row(canonical_row()), "audio_path": ["same.wav#0:1"], "svad_bounds": [[0, 1]]}
    acoustic = augment(Dataset.from_list([row]), **acoustic_config)[0]
    canonical = augment(Dataset.from_list([row]), **canonical_config)[0]
    assert canonical["prompt"] == acoustic["prompt"]
    assert canonical["audio_path"] == acoustic["audio_path"]
    assert canonical["extra_info"]["svad_bounds"] == acoustic["extra_info"]["svad_bounds"]
    assert canonical["reward_model"]["ground_truth"] == CANONICAL
    assert acoustic["reward_model"]["ground_truth"] == ACOUSTIC
    assert canonical["extra_info"]["keywords"] == [ENTITY["canonical"]]
    assert acoustic["extra_info"]["keywords"] == [ENTITY["acoustic"]]
    assert canonical["extra_info"]["reference"] == "canonical"
    assert canonical["data_source"] == "voice_code_bench_canonical_basic"
    base = OmegaConf.load(config_dir / "v2611_dev/base.yaml")
    rewards = OmegaConf.load(config_dir / "reward/asr.yaml")
    assert base.reward_map.voice_code_bench == "val_openasr_en"
    assert base.reward_map.voice_code_bench_canonical_basic == "val_openasr_canonical_basic"
    assert rewards.rewards["val_openasr_canonical_basic"].name == "openasr_canonical_basic_eval"


def test_canonical_eval_config_composes():
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config/v2611_dev/eval"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="eval_voice_code_bench_canonical_basic")
    source = config.data.val_data[0][0]
    assert source.post_process.add_field.fields.data_source == "voice_code_bench_canonical_basic"
    assert "voice_code_bench_canonical" in source.pre_process
    assert config.reward_map.voice_code_bench == "val_openasr_en"
    assert config.reward_map.voice_code_bench_canonical_basic == "val_openasr_canonical_basic"


def test_resample_16k_pcm16_downmixes_with_soxr_vhq(tmp_path):
    import io

    import numpy as np
    import soundfile as sf
    import soxr

    rate = 48000
    time = np.arange(rate) / rate
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * time), 0.25 * np.sin(2 * np.pi * 220 * time)], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, rate, subtype="PCM_16")
    samples, payload = resample_16k_pcm16(path)
    source, _ = sf.read(path, dtype="float32", always_2d=True)
    expected = soxr.resample(source.mean(axis=1), rate, 16000, quality="VHQ")
    assert samples.dtype == np.int16 and len(samples) == 16000
    assert np.abs(samples / 32768.0 - expected).max() < 2 / 32768
    decoded, decoded_rate = sf.read(io.BytesIO(payload), dtype="int16")
    assert decoded_rate == 16000 and np.array_equal(decoded, samples)
