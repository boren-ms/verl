"""Waveform and seed invariants for the L1 rollout augmentation."""

import numpy as np
import pytest

from recipe.phimm.agentic.rollout_augment import augment_audio


def augment(audio, options=None, **kwargs):
    return augment_audio(
        audio,
        {"enable": True, "prob": 1, **(options or {})},
        **{"training": True, "parent_id": "recording-1", "segment_index": 0, "global_step": 200, **kwargs},
    )


def test_same_seed_is_bitwise_equal_and_source_is_unchanged():
    waveform = np.random.default_rng(42).normal(size=16000 * 30).astype(np.float32)
    original = waveform.copy()
    audio = waveform, 16000
    expected, sr = augment(audio)
    for _ in range(8):
        np.testing.assert_array_equal(augment(audio)[0], expected)
    np.testing.assert_array_equal(waveform, original)
    assert sr == 16000 and expected.shape == waveform.shape and expected.dtype == waveform.dtype
    assert np.isfinite(expected).all()
    assert not np.array_equal(expected, waveform)


@pytest.mark.parametrize("options,training", [({"enable": False}, True), ({}, False), ({"prob": 0}, True)])
def test_disabled_and_validation_preserve_original_object(options, training):
    audio = np.ones(80000, dtype=np.float32), 16000
    assert augment(audio, options, training=training) is audio


@pytest.mark.parametrize("field,value", [("parent_id", "other"), ("segment_index", 1), ("global_step", 201)])
def test_each_seed_component_changes_mask(field, value):
    audio = np.ones(80000, dtype=np.float32), 16000
    assert not np.array_equal(augment(audio)[0], augment(audio, **{field: value})[0])


def test_time_masks_stay_zero_and_respect_duration_budget():
    audio = np.ones(16000 * 30, dtype=np.float32), 16000
    output, _ = augment(audio)
    masked = np.count_nonzero(output == 0)
    assert 0 < masked <= int(len(output) * 0.08)


@pytest.mark.parametrize("field", ["parent_id", "global_step"])
def test_missing_identity_fails_closed(field):
    with pytest.raises(ValueError, match="requires"):
        augment((np.ones(80000), 16000), **{field: None})


def test_validation_needs_no_training_identity():
    audio = np.ones(80000), 16000
    assert augment(audio, training=False, parent_id=None, global_step=None) is audio
