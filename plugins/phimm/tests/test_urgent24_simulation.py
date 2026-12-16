"""URGENT empirical planning and fail-closed WER acceptance tests."""

import json
import os

import numpy as np
import pytest

from recipe.phimm.tools.urgent24_simulate import (
    augmentation_parameters,
    groups_for,
    load_official,
    read_meta,
    sample_plan,
    snr_group,
    substitute_late_rir,
    summarize,
    write_meta,
)
from recipe.phimm.tools.urgent24_wer_report import aggregate, compare, load_results


@pytest.fixture
def meta():
    return [
        {
            "id": f"fileid_{index}",
            "fs": "24000" if index < 6 else "16000",
            "length": "16000",
            "speech_uid": f"speech_{index}",
            "noise_uid": f"noise_{index}",
            "rir_uid": "none" if index % 2 else "rir_shared",
            "snr_dB": str(index * 2 - 5),
            "augmentation": ("none", "clipping(min=0.1,max=0.9)", "bandwidth_limitation-polyphase->8000")[index % 3],
            "text": 'An "unescaped" quote.',
        }
        for index in range(10)
    ]


@pytest.mark.parametrize("speech_kind", ["dry", "reference"])
def test_empirical_plan_preserves_joint_distribution(meta, speech_kind):
    planned = sample_plan(meta, 1, speech_kind)
    assert summarize(meta) == summarize(planned)
    assert planned == sample_plan(meta, 1, speech_kind)
    assert planned != sample_plan(meta, 2, speech_kind)
    assert [row["id"] for row in meta] == [row["id"] for row in planned]
    for original, row in zip(meta, planned, strict=True):
        donor = next(item for item in meta if item["id"] == row["parameter_donor_id"])
        assert donor["fs"] == original["fs"]
        if speech_kind == "reference":
            assert row["rir_uid"] == original["rir_uid"]


def test_official_param_identity(meta):
    planned = sample_plan(meta, 17, official_param=True)
    assert all(row["parameter_donor_id"] == row["id"] for row in planned)
    assert summarize(meta) == summarize(planned)


def test_meta_handles_unescaped_quotes(meta, tmp_path):
    path = tmp_path / "meta.tsv"
    write_meta(path, meta)
    assert read_meta(path) == meta


@pytest.mark.parametrize("value", ["codec-opus", "bandwidth_limitation-polyphase->48000", "clipping(min=0.8,max=0.1)"])
def test_unknown_or_invalid_augmentation_rejected(value):
    with pytest.raises(ValueError):
        augmentation_parameters(value, 24000)


@pytest.mark.parametrize("value,expected", [(-5, "[-5,0)"), (0, "[0,5)"), (20, "[15,20]"), (21, "outside_test_range")])
def test_snr_bins(value, expected):
    assert snr_group(value) == expected


def counts(meta, errors=1, references=10):
    return {row["id"]: {"n_err": errors, "n_ref": references, "gts": row["text"], "output": "same"} for row in meta}


def run(meta, results):
    return {"results": results, "groups": aggregate(results, meta)}


def test_pooled_wer_not_mean_utterance(meta):
    results = counts(meta)
    results["fileid_0"]["n_ref"] = 100
    pooled = aggregate(results, meta)["overall"]["wer"]
    assert pooled == pytest.approx(10 / 190)
    assert pooled != pytest.approx(np.mean([row["n_err"] / row["n_ref"] for row in results.values()]))


def test_baseline_requires_third_when_outputs_differ(meta):
    first = counts(meta)
    second = counts(meta)
    second["fileid_0"]["output"] = "different"
    with pytest.raises(ValueError, match="third"):
        compare([run(meta, first), run(meta, second)], {})


def test_group_threshold_measured_independently(meta):
    first = counts(meta)
    second = counts(meta)
    second["fileid_0"]["n_err"] = 2
    report = compare([run(meta, first), run(meta, second), run(meta, first)], {"seed0": run(meta, first)}, 1)
    overall = next(row for row in report["groups"] if row["group"] == "overall")
    assert overall["A_mean"] == pytest.approx((0.1 + 0.11 + 0.1) / 3)
    assert overall["threshold"] == pytest.approx(0.11 / overall["A_mean"] - 1)
    assert overall["variants"]["seed0"]["deviation_1_minus_B_over_A"] > 0


def test_zero_baseline_never_passes(meta):
    results = counts(meta, errors=0)
    report = compare([run(meta, results)] * 2, {"seed0": run(meta, results)}, 1)
    assert report["passed"]["seed0"] is False
    assert all(row["threshold"] is None for row in report["groups"])


def test_small_groups_not_hard_gate(meta):
    results = counts(meta)
    report = compare([run(meta, results)] * 2, {"seed0": run(meta, results)}, 100)
    assert not any(row["hard_gate"] for row in report["groups"])
    assert report["passed"]["seed0"] is False


def test_result_duplicate_missing_and_unknown_ids_fail(meta, tmp_path):
    path = tmp_path / "details.jsonl"
    row = {"id": "fileid_0", "n_err": 1, "n_ref": 10}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Missing"):
        load_results(path, meta)
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_results(path, meta)


def test_groups_include_true_degradation(meta):
    assert "augmentation/clipping" in groups_for(meta[1])
    assert "bandwidth_fs/8000" in groups_for(meta[2])


def test_substitute_rir_removes_early_and_aligns_tail():
    reference = np.zeros((1, 200))
    reference[0, 0] = 1
    rir = np.zeros((1, 120))
    rir[0, 10] = 2
    rir[0, 30] = 1
    rir[0, 70] = 0.5
    noisy, audit = substitute_late_rir(reference, rir, 1000)
    assert noisy[0, 0] == 1
    assert noisy[0, 20] == 0
    assert noisy[0, 60] == pytest.approx(0.5 / np.sqrt(5))
    assert audit["onset_samples_removed"] == 10
    assert audit["late_to_early_energy"] == pytest.approx(0.25 / 5)


@pytest.fixture
def upstream():
    checkout = os.environ.get("URGENT24_OFFICIAL_CHECKOUT")
    if not checkout:
        pytest.skip("Set URGENT24_OFFICIAL_CHECKOUT for pinned upstream acoustic tests")
    return load_official(checkout)


@pytest.mark.parametrize("snr", [-5, 0, 7.5, 20])
def test_official_nonsilent_snr(upstream, snr):
    rng = np.random.default_rng(42)
    speech = rng.normal(size=(1, 16000)) * 0.1
    noise = rng.normal(size=(1, 22000))
    mixed, scaled = upstream.mix_noise(speech, noise, snr, np.random.default_rng(123))
    speech_power = (speech[upstream.detect_non_silence(speech)] ** 2).mean()
    noise_power = (scaled[upstream.detect_non_silence(scaled)] ** 2).mean()
    assert 10 * np.log10(speech_power / noise_power) == pytest.approx(snr, abs=1e-8)
    np.testing.assert_allclose(mixed - scaled, speech, atol=1e-12)


@pytest.mark.parametrize("method", ["kaiser_best", "kaiser_fast", "scipy", "polyphase"])
def test_official_bandwidth_length_and_attenuation(upstream, method):
    sample_rate = 24000
    waveform = np.sin(2 * np.pi * 9000 * np.arange(sample_rate) / sample_rate)[None, :]
    result = upstream.bandwidth_limitation(waveform, sample_rate, 8000, method)
    assert result.shape == waveform.shape
    assert np.mean(result**2) < np.mean(waveform**2) * 0.01


def test_official_quantile_clipping(upstream):
    waveform = np.arange(1000, dtype=float)[None, :]
    result = upstream.clipping(waveform, 0.13, 0.87)
    assert result.min() == pytest.approx(np.quantile(waveform, 0.13))
    assert result.max() == pytest.approx(np.quantile(waveform, 0.87))
