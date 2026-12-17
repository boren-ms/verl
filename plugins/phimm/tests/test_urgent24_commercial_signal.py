"""Signal-only RIR and per-file MUSAN audit checks."""

import json

import numpy as np
import pytest

from recipe.phimm.tools.urgent24_commercial_noise import prepare_candidates
from recipe.phimm.tools.urgent24_commercial_rir import archive_matching
from recipe.phimm.tools.urgent24_commercial_signal import (
    audit_musan_noise,
    match_rir_distribution,
    noise_statistics,
    rir_statistics,
)


def test_exponential_rir_rt60_and_gain_invariance():
    sample_rate = 16000
    times = np.arange(sample_rate * 2) / sample_rate
    response = np.exp(-3 * np.log(10) * times / 0.6)
    measurements = rir_statistics(response, sample_rate)
    assert measurements["rt60_t20_s"] == pytest.approx(0.6, rel=0.01)
    scaled = rir_statistics(response * 0.012, sample_rate)
    for field in ("rt60_t20_s", "drr_db", "c50_db"):
        assert measurements[field] == pytest.approx(scaled[field])
    assert not measurements["potentially_truncated"]


def test_rir_direct_window_and_delay():
    response = np.zeros(16000)
    response[1600] = 1
    response[1600 + 160] = 0.5
    response[1600 + 1600] = 0.25
    measurements = rir_statistics(response, 16000)
    assert measurements["direct_peak_s"] == 0.1
    assert measurements["drr_db"] == pytest.approx(10 * np.log10(1 / (0.25 + 0.0625)))
    assert measurements["c50_db"] == pytest.approx(10 * np.log10(1.25 / 0.0625))
    for invalid in (np.zeros(100), np.ones((100, 2)), np.array([np.nan] * 100)):
        with pytest.raises(ValueError):
            rir_statistics(invalid, 16000)


def test_rir_match_is_signal_only():
    targets = [{"id": "target", "rt60_t20_s": 0.6, "drr_db": 3, "c50_db": 8}]
    candidates = [
        {"id": "distant", "rt60_t20_s": 1.6, "drr_db": -3, "c50_db": 1},
        {"id": "near", "rt60_t20_s": 0.61, "drr_db": 3.1, "c50_db": 8.1},
    ]
    match = match_rir_distribution(targets, candidates)
    assert match["assignments"][0]["candidate_id"] == "near"
    with pytest.raises(ValueError):
        match_rir_distribution(targets, [])


def test_musan_uses_per_file_notice_and_rejects_missing():
    members = [f"noise/sound-bible/noise-sound-bible-{index:04}.wav" for index in range(3)]
    members.append("noise/free-sound/noise-free-sound-0000.wav")
    free_license = "All selected recordings were marked as in the Public Domain on Free Sound."
    bible_license = (
        "noise-sound-bible-0000\nLicense: Attribution 3.0\nRecorded by Author\n"
        "================\nnoise-sound-bible-0001\nLicense: Attribution Noncommercial 3.0\n"
    )
    rows = audit_musan_noise(members, free_license, bible_license)
    assert [row["tier"] for row in rows] == ["A", "A", "unverified", "unverified"]
    assert not any(row["approved_for_use"] for row in rows)
    with pytest.raises(ValueError, match="Duplicate MUSAN"):
        audit_musan_noise(members * 2, free_license, bible_license)


def test_noise_metrics_reuse_fixed_silero_protocol(monkeypatch):
    def fake_timestamps(audio, model, **kwargs):
        assert kwargs == {
            "sampling_rate": 16000,
            "threshold": 0.5,
            "min_speech_duration_ms": 250,
            "min_silence_duration_ms": 100,
            "speech_pad_ms": 30,
        }
        return [{"start": 0, "end": 1600}] if len(audio) >= 1600 else []

    monkeypatch.setattr("silero_vad.get_speech_timestamps", fake_timestamps)
    noise = np.random.default_rng(42).standard_normal(16000).astype("float32")
    statistics = noise_statistics(noise, 16000, object())
    assert statistics["speech_fraction_silero"] == pytest.approx(0.1)
    assert 7000 < statistics["rolloff95_hz"] < 8000
    assert 0.9 < statistics["spectral_flatness"] <= 1
    assert 0 < statistics["short_time_energy_cv"] < 1
    assert 0 < statistics["normalized_spectral_l1_change"] < 2
    short = noise_statistics(noise[:512], 48000, object())
    assert short["short_source_wrapped_to_1024"]
    assert short["source_samples_16k"] == 171
    assert short["speech_fraction_silero"] == 0
    assert all(np.isfinite(value) for value in short.values())


def test_candidate_receipts_cannot_override_license_and_radio_gates(tmp_path):
    but_path = tmp_path / "but.json"
    receipts = tmp_path / "receipts.jsonl"
    but_path.write_text(json.dumps({"eligible": [{"room": "VUT_FIT_Q301", "license": "CC-BY-4.0"}]}))
    receipts.write_text("")
    with pytest.raises(ValueError, match="Radio-bearing"):
        prepare_candidates(but_path, receipts)
    but_path.write_text(json.dumps({"eligible": []}))
    receipts.write_text(
        json.dumps({"approved_for_use": True, "license": "https://creativecommons.org/licenses/by-nc/4.0/"})
    )
    with pytest.raises(ValueError, match="non-A license"):
        prepare_candidates(but_path, receipts)


def test_rir_archive_only_exports_selected_candidates(tmp_path, monkeypatch):
    copies = []
    monkeypatch.setattr("blobfile.copy", lambda source, target, **kwargs: copies.append((source, target)))
    candidates = [
        {"id": "synthetic", "source": "pyroomacoustics", "local_path": "own.wav", "sha256": "own", "license": "own"},
        {"id": "but", "source": "BUT", "audio_path": "az://but/rir.wav", "sha256": "but", "license": "CC-BY-4.0"},
        {"id": "unused", "source": "pyroomacoustics", "local_path": "unused.wav"},
    ]
    matching = {"assignments": [{"candidate_id": "synthetic"}, {"candidate_id": "but"}]}
    archive_matching(tmp_path, candidates, matching, "az://owned/commercial")
    configuration = json.loads((tmp_path / "rir_signal_configuration.json").read_text())
    assert set(configuration["assets"]) == {"synthetic", "but"}
    assert configuration["assets"]["but"]["blob"] == "az://but/rir.wav"
    assert len(copies) == 2
    assert copies[0] == ("own.wav", "az://owned/commercial/rirs/synthetic.wav")
    with pytest.raises(ValueError, match="Azure"):
        archive_matching(tmp_path, candidates, matching, "https://unapproved.example")
