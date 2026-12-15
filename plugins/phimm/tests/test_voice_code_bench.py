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

import pytest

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
