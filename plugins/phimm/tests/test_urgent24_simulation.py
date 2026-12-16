"""URGENT empirical planning and fail-closed WER acceptance tests."""

import json
import os

import numpy as np
import pytest

from recipe.phimm.tools.urgent24_simulate import (
    augmentation_parameters,
    groups_for,
    load_official,
    noise_source,
    read_meta,
    render_reference,
    rir_source,
    sample_plan,
    sample_stratified_plan,
    snr_group,
    substitute_late_rir,
    summarize,
    transfer_direct_peak,
    transfer_early_to_full,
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


def test_stratified_plan_keeps_sentence_groups(meta):
    for row in meta:
        row["noise_uid"] = f"tut_urban_acoustic_scenes_2018_eval_{row['id']}"
    noise_uids = {row["noise_uid"] for row in meta}
    noise_uids.add("tut_urban_acoustic_scenes_2018_eval_additional")
    planned = sample_stratified_plan(meta, 1, noise_uids)
    assert planned == sample_stratified_plan(meta, 1, noise_uids)
    assert planned != sample_stratified_plan(meta, 2, noise_uids)
    for original, row in zip(meta, planned, strict=True):
        assert row["id"] == original["id"]
        assert row["fs"] == original["fs"]
        assert row["length"] == original["length"]
        assert snr_group(row["snr_dB"]) == snr_group(original["snr_dB"])
        assert (
            augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"]
            == augmentation_parameters(original["augmentation"], int(original["fs"]))["kind"]
        )
        assert row["reference_rir_uid"] == original["rir_uid"]
        assert (row["rir_uid"] == "none") == (original["rir_uid"] == "none")
        assert noise_source(row["noise_uid"]) == noise_source(original["noise_uid"])
        assert rir_source(row["rir_uid"]) == rir_source(original["rir_uid"])
    assert sorted(row["snr_dB"] for row in planned) == sorted(row["snr_dB"] for row in meta)
    assert sorted(row["augmentation"] for row in planned) == sorted(row["augmentation"] for row in meta)


def test_stratified_noise_offset_diagnostic(meta):
    noise_uids = {row["noise_uid"] for row in meta}
    planned = sample_stratified_plan(meta, 3, noise_uids, keep_noise_uid=True)
    randomized = sample_stratified_plan(meta, 3, noise_uids)
    assert [row["noise_uid"] for row in planned] == [row["noise_uid"] for row in meta]
    assert all("noise_crop_seed" in row for row in planned)
    for diagnostic, original in zip(planned, randomized, strict=True):
        assert {key: value for key, value in diagnostic.items() if key != "noise_uid"} == {
            key: value for key, value in original.items() if key != "noise_uid"
        }


def test_stratified_fixed_materials(meta):
    meta[2]["augmentation"] = "bandwidth_limitation-kaiser_fast->16000"
    meta[5]["augmentation"] = "bandwidth_limitation-scipy->8000"
    meta[0]["rir_uid"] = "rir_first"
    meta[2]["rir_uid"] = "rir_second"
    noise_uids = {row["noise_uid"] for row in meta}
    planned = sample_stratified_plan(meta, 3, noise_uids, True, True, True)
    randomized = sample_stratified_plan(meta, 3, noise_uids)
    another_seed = sample_stratified_plan(meta, 4, noise_uids, True, True, True)
    assert planned == sample_stratified_plan(meta, 3, noise_uids, True, True, True)
    assert [row["noise_crop_seed"] for row in planned] != [row["noise_crop_seed"] for row in another_seed]
    for source, fixed, random in zip(meta, planned, randomized, strict=True):
        assert fixed["noise_uid"] == source["noise_uid"]
        assert fixed["rir_uid"] == source["rir_uid"]
        assert fixed["fs"] == source["fs"]
        assert fixed["reference_rir_uid"] == source["rir_uid"]
        assert fixed["snr_dB"] == random["snr_dB"]
        assert snr_group(fixed["snr_dB"]) == snr_group(source["snr_dB"])
        assert fixed["noise_crop_seed"] == random["noise_crop_seed"]
        kind = augmentation_parameters(source["augmentation"], int(source["fs"]))["kind"]
        if kind == "bandwidth_limitation":
            assert fixed["augmentation"] == source["augmentation"]
            assert fixed["augmentation_donor_id"] == source["id"]
        else:
            assert fixed["augmentation"] == random["augmentation"]


def test_noise_source_wham_filename():
    assert noise_source("file226_033600000_loc07_day1") == "WHAM"


def test_stratified_missing_noise_pool_rejected(meta):
    with pytest.raises(ValueError, match="Missing noise"):
        sample_stratified_plan(meta, 0, set())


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


def test_original_rir_transfer_does_not_convolve_early_twice():
    import scipy.signal

    dry = np.random.default_rng(42).standard_normal((1, 2000)) * 0.1
    dry[:, :100] = 0
    dry[:, -100:] = 0
    early = np.zeros((1, 200))
    early[0, 10] = 1
    early[0, 30] = 0.2
    full = early.copy()
    full[0, 100] = 0.3
    reference = scipy.signal.convolve(dry, early)[:, : dry.shape[-1]]
    expected = scipy.signal.convolve(dry, full)[:, : dry.shape[-1]]
    restored, audit = transfer_early_to_full(reference, full, early)
    np.testing.assert_allclose(restored, expected, atol=1e-8)
    assert audit["late_gain"] == 1
    assert audit["late_to_early_energy"] == pytest.approx(0.09 / 1.04)


def test_original_rir_transfer_identity_without_late():
    reference = np.random.default_rng(0).normal(size=(1, 100))
    impulse = np.array([[0.0, 1.0, 0.3]])
    restored, audit = transfer_early_to_full(reference, impulse, impulse)
    np.testing.assert_array_equal(restored, reference)
    assert audit["late_to_early_energy"] == 0


def test_original_rir_exchange_uses_reference_early_with_different_lengths():
    import scipy.signal

    dry = np.random.default_rng(42).normal(size=(1, 2000))
    dry[:, :100] = 0
    dry[:, -100:] = 0
    original = np.array([[0, -2.0, 0, 0.1]])
    donor_early = np.zeros((1, 200))
    donor_early[0, 10] = 1
    donor_early[0, 30] = 0.2
    donor_full = donor_early.copy()
    donor_full[0, 100] = 0.3
    reference = scipy.signal.convolve(dry, original)[:, : dry.shape[-1]]
    noisy, audit = transfer_early_to_full(reference, donor_full, donor_early, reference_early=original)
    clean, _ = transfer_early_to_full(reference, donor_early, donor_early, reference_early=original)
    np.testing.assert_allclose(noisy, scipy.signal.convolve(dry, donor_full)[:, : dry.shape[-1]], atol=1e-7)
    np.testing.assert_allclose(clean, scipy.signal.convolve(dry, donor_early)[:, : dry.shape[-1]], atol=1e-7)
    assert audit["exchanges_rir"] is True


def test_original_rir_exchange_rejects_silent_original():
    with pytest.raises(ValueError, match="nonzero"):
        transfer_early_to_full(np.ones((1, 100)), np.ones((1, 10)), np.ones((1, 10)), reference_early=np.zeros((1, 5)))


@pytest.mark.parametrize("late_gain", [0, 0.5, 2])
def test_original_rir_exchange_scales_only_donor_late(late_gain):
    import scipy.signal

    dry = np.random.default_rng(42).normal(size=(1, 2000))
    dry[:, :100] = 0
    dry[:, -100:] = 0
    original = np.array([[0, -2.0, 0, 0.1]])
    donor_early = np.zeros((1, 200))
    donor_early[0, 10] = 1
    donor_early[0, 30] = 0.2
    donor_full = donor_early.copy()
    donor_full[0, 100] = 0.3
    reference = scipy.signal.convolve(dry, original)[:, : dry.shape[-1]]
    restored, audit = transfer_early_to_full(
        reference, donor_full, donor_early, reference_early=original, late_gain=late_gain
    )
    expected_rir = donor_early + late_gain * (donor_full - donor_early)
    expected = scipy.signal.convolve(dry, expected_rir)[:, : dry.shape[-1]]
    np.testing.assert_allclose(restored, expected, atol=1e-7)
    assert audit["late_gain"] == late_gain
    assert audit["late_to_early_energy"] == pytest.approx(late_gain**2 * 0.09 / 1.04)


@pytest.mark.parametrize("late_gain", [-1, float("nan"), float("inf")])
def test_original_rir_transfer_rejects_bad_late_gain(late_gain):
    with pytest.raises(ValueError, match="late_gain"):
        transfer_early_to_full(np.ones((1, 100)), np.ones((1, 10)), np.ones((1, 10)), late_gain=late_gain)


@pytest.mark.parametrize("reference_rir_path", [None, "original"])
def test_reference_render_passes_late_gain_to_regularized_inverse(reference_rir_path):
    from types import SimpleNamespace

    early = np.zeros((1, 200))
    early[0, 0] = 1
    full = early.copy()
    full[0, 100] = 0.3
    waveforms = {"source": early, "rir": full, "original": early, "noise": np.zeros_like(early)}
    saved = {}
    official = SimpleNamespace(
        read_audio=lambda path, **kwargs: (waveforms[path], 1000),
        estimate_early_rir=lambda waveform, **kwargs: early,
        mix_noise=lambda waveform, noise, **kwargs: (waveform, noise),
        save_audio=lambda waveform, path, sample_rate: saved.update({path: waveform}),
    )
    info = {
        "id": "fileid_0",
        "fs": "1000",
        "snr_dB": "0",
        "augmentation": "none",
        "clean_path": "clean",
        "noisy_path": "noisy",
    }
    audit = render_reference(
        official,
        info,
        "source",
        "noise",
        "rir",
        late_gain=0.5,
        rir_policy="original-transfer",
        reference_rir_path=reference_rir_path,
    )
    assert saved["noisy"][0, 100] == pytest.approx(0.135, abs=1e-8)
    assert saved["clean"][0, 100] == 0
    assert audit["late_gain"] == 0.5


@pytest.mark.parametrize("regularization", [0, -1, float("nan"), float("inf")])
def test_original_rir_transfer_rejects_bad_regularization(regularization):
    with pytest.raises(ValueError, match="regularization"):
        transfer_early_to_full(np.ones((1, 100)), np.ones((1, 10)), np.ones((1, 10)), regularization)


def test_original_rir_transfer_rejects_silent_early():
    with pytest.raises(ValueError, match="nonzero"):
        transfer_early_to_full(np.ones((1, 100)), np.ones((1, 10)), np.zeros((1, 10)))


def test_direct_peak_inverse_exact_for_delayed_impulse():
    import scipy.signal

    dry = np.random.default_rng(42).normal(size=(1, 1000))
    early = np.zeros((1, 100))
    early[0, 10] = -2
    full = early.copy()
    full[0, 80] = 0.3
    reference = scipy.signal.convolve(dry, early)[:, :1000]
    noisy, clean, audit = transfer_direct_peak(reference, full, early, early)
    np.testing.assert_allclose(noisy, scipy.signal.convolve(dry, full)[:, :1000], atol=1e-12)
    np.testing.assert_array_equal(clean, reference)
    assert audit["original_peak_index"] == 10


def test_direct_peak_exchange_uses_original_early():
    import scipy.signal

    dry = np.random.default_rng(0).normal(size=(1, 1000))
    original = np.array([[0, -2.0]])
    donor_early = np.array([[0, 0, 1.0, 0]])
    donor_full = np.array([[0, 0, 1.0, 0.2]])
    reference = scipy.signal.convolve(dry, original)[:, :1000]
    noisy, clean, _ = transfer_direct_peak(reference, donor_full, donor_early, original)
    np.testing.assert_allclose(noisy, scipy.signal.convolve(dry, donor_full)[:, :1000], atol=1e-12)
    np.testing.assert_allclose(clean, scipy.signal.convolve(dry, donor_early)[:, :1000], atol=1e-12)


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
