import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "src/recipe/phimm/tools/urgent24_offset_analysis.py"
SPEC = importlib.util.spec_from_file_location("urgent24_offset_analysis", MODULE_PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_holm_preserves_input_order_and_bounds():
    assert analysis.holm_adjust([0.03, 0.001, 0.02]) == pytest.approx([0.04, 0.003, 0.04])
    assert analysis.holm_adjust([0.9, 0.8]) == [1, 1]
    assert analysis.holm_adjust([]) == []


def test_relative_position_requires_identifiable_crop():
    assert analysis.relative_position(25, 200, 100) == 0.25
    assert analysis.relative_position(0, 100, 100) is None
    assert analysis.relative_position(50, 100, 200) is None
    with pytest.raises(ValueError):
        analysis.relative_position(100, 200, 100)
    with pytest.raises(ValueError):
        analysis.relative_position(-1, 200, 100)


@pytest.mark.parametrize("uid,family", [("tut_urban_42", "TUT"), ("file237_3", "WHAM"), ("DKITCHEN_ch01", "DEMAND")])
def test_known_sources(uid, family):
    assert analysis.source_family(uid) == family


def signal_records(changed_metrics):
    metrics = ("raw_rms", "frame_energy_cv", "silero_speech_fraction", "rolloff95_hz", "normalized_spectral_l1_change")
    return [
        {
            "noise_uid": f"tut_{index}",
            "augmentation": "none",
            "family": "TUT",
            "official": {metric: 2.0 if metric in changed_metrics else 1.0 for metric in metrics},
            "random_mean": {metric: 1.0 for metric in metrics},
        }
        for index in range(30)
    ]


def test_signal_gate_requires_consistency_in_multiple_metrics():
    assert not analysis.paired_signal_statistics(signal_records([]))["signal_gate"]
    assert not analysis.paired_signal_statistics(signal_records(["raw_rms"]))["signal_gate"]
    assert analysis.paired_signal_statistics(signal_records(["raw_rms", "frame_energy_cv"]))["signal_gate"]


def test_uid_repetitions_do_not_inflate_signal_sample_count():
    result = analysis.paired_signal_statistics(signal_records([]) * 3)
    assert result["groups"]["none"][0]["utterances"] == 90
    assert result["groups"]["none"][0]["noise_UIDs"] == 30


def test_public_fileid_rule_detected_without_wer():
    import numpy as np

    rows = [
        {
            "id": f"fileid_{index}",
            "noise_uid": f"tut_{index}",
            "noise_frames": 100000,
            "speech_frames": 10000,
            "fs": 16000,
            "offset": int(np.random.default_rng(index).integers(90000)),
            "r": 0.5,
        }
        for index in range(1, 21)
    ]
    result = {item["rule"]: item for item in analysis.predefined_rules(rows)}
    assert result["default_rng_fileid_plus_0"]["fraction"] == 1
    assert result["start"]["fraction"] == 0


def test_meta_quotes_cannot_hide_rows(tmp_path):
    header = "id\tnoise_uid\tfs\tlength\tsnr_dB\taugmentation\trir_uid\ttext\n"
    rows = [f'fileid_{index}\ttut_1\t16000\t16000\t5\tnone\tnone\t"unclosed quote\n' for index in range(1, 1001)]
    (tmp_path / "meta.tsv").write_text(header + "".join(rows))
    (tmp_path / "provenance.json").write_text(
        json.dumps({"sources": [{"official_uid": "tut_1", "duration_s": 10, "sample_rate": 16000}]})
    )
    (tmp_path / "offsets.json").write_text(
        json.dumps([{"id": f"fileid_{index}", "offset": 100} for index in range(1, 1001)])
    )
    (tmp_path / "waveforms.json").write_text(
        json.dumps(
            {
                "measurements": [
                    {"id": f"fileid_{index}", "waveform_correlation": 1 if index != 1000 else 0.96}
                    for index in range(1, 1001)
                ]
            }
        )
    )
    verified, excluded = analysis.verified_rows(tmp_path)
    assert len(verified) == 999
    assert [row["id"] for row in excluded] == ["fileid_1000"]
