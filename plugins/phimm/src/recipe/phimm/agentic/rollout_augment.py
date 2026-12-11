"""Deterministic waveform masking shared by sampled and greedy trajectories."""

import hashlib
import json

import numpy as np


def augment_audio(audio, options, *, training, parent_id, segment_index, global_step):
    """Return a new waveform only for enabled training augmentation.

    Use a process-independent digest: Python's hash() is salted per worker.
    The seed deliberately excludes trajectory/session IDs and sampling params.
    """
    if not training or not options.get("enable", False):
        return audio
    if parent_id is None or global_step is None:
        raise ValueError("Rollout augmentation requires extra_info.id and global_steps")
    prob = options.get("prob", 0.5)
    rate = options.get("time_mask_per_sec", 0.2)
    max_s = options.get("time_mask_max_s", 0.4)
    count = options.get("freq_masks", 2)
    max_hz = options.get("freq_mask_max_hz", 400.0)
    if not 0 <= prob <= 1 or rate < 0 or max_s < 0 or max_hz < 0:
        raise ValueError("Invalid rollout augmentation probability or mask bounds")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("freq_masks must be a nonnegative integer")
    identity = json.dumps([parent_id, segment_index, global_step], ensure_ascii=False, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:16], "little")
    rng = np.random.default_rng(seed)
    if rng.random() >= prob:
        return audio
    waveform, sample_rate = audio
    from scipy.signal import butter, sosfilt

    masked = np.array(waveform, copy=True)
    # Apply band stops first so time masks remain exactly zero after filtering.
    upper_hz = min(7000.0, sample_rate / 2 - 1)
    for _ in range(count):
        width = rng.uniform(0, min(max_hz, upper_hz - 100))
        low = rng.uniform(100, upper_hz - width)
        if width > 0:
            sos = butter(2, [low, low + width], btype="bandstop", fs=sample_rate, output="sos")
            masked = sosfilt(sos, masked).astype(waveform.dtype, copy=False)
    for _ in range(int(len(masked) / sample_rate * rate)):
        size = min(len(masked), int(rng.uniform(0, max_s) * sample_rate))
        start = rng.integers(0, len(masked) - size + 1)
        masked[start : start + size] = 0
    return masked, sample_rate
