"""Measure signal-only commercial candidates without consulting ASR outcomes."""

import math
import re

import numpy as np


def noise_statistics(waveform, sample_rate, vad_model):
    import torch
    from scipy import signal
    from silero_vad import get_speech_timestamps

    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim != 1 or len(audio) < 2 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono noise with at least two samples")
    divisor = math.gcd(sample_rate, 16000)
    audio = signal.resample_poly(audio, 16000 // divisor, sample_rate // divisor)
    source_samples_16k = len(audio)
    if len(audio) < 1024:
        audio = np.pad(audio, (0, 1024 - len(audio)), mode="wrap")
    segments = get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=16000,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
    )
    fraction = sum(segment["end"] - segment["start"] for segment in segments) / len(audio)
    frequencies, _, spectra = signal.stft(audio, fs=16000, nperseg=512, noverlap=256, boundary=None, padded=False)
    power = np.abs(spectra).astype("float64") ** 2
    average = power.mean(axis=1)
    total = average.sum()
    rolloff = float(frequencies[min(np.searchsorted(np.cumsum(average), 0.95 * total), len(frequencies) - 1)])
    flatness = float(np.exp(np.log(average + 1e-20).mean()) / (average.mean() + 1e-20))
    energy = power.sum(axis=0)
    normalized = power / (power.sum(axis=0, keepdims=True) + 1e-20)
    return {
        "speech_fraction_silero": fraction,
        "rolloff95_hz": rolloff,
        "spectral_flatness": flatness,
        "short_time_energy_cv": float(energy.std() / (energy.mean() + 1e-20)),
        "normalized_spectral_l1_change": float(np.abs(np.diff(normalized, axis=1)).sum(axis=0).mean()),
        "source_samples_16k": source_samples_16k,
        "short_source_wrapped_to_1024": source_samples_16k < 1024,
    }


def rir_statistics(waveform, sample_rate):
    response = np.asarray(waveform, dtype=np.float64)
    if response.ndim != 1 or len(response) < 10 or sample_rate <= 0 or not np.isfinite(response).all():
        raise ValueError("Expected a finite mono RIR and positive sample rate")
    power = response**2
    peak = int(np.argmax(power))
    if power[peak] == 0:
        raise ValueError("Silent RIR")
    onset = int(np.flatnonzero(power >= power[peak] * 0.01)[0])
    direct_radius = max(1, round(0.0025 * sample_rate))
    direct_start = max(0, peak - direct_radius)
    direct_end = min(len(power), peak + direct_radius + 1)
    direct_energy = float(power[direct_start:direct_end].sum())
    reverberant_energy = float(power.sum() - direct_energy)
    fifty_ms = min(len(power), onset + round(0.05 * sample_rate))
    early_energy = float(power[onset:fifty_ms].sum())
    late_energy = float(power[fifty_ms:].sum())
    decay_power = power[onset:]
    cumulative = np.cumsum(decay_power[::-1])[::-1]
    decay_db = 10 * np.log10(np.maximum(cumulative / cumulative[0], 1e-30))
    times = np.arange(len(decay_db)) / sample_rate
    region = (decay_db <= -5) & (decay_db >= -25)
    rt60 = None
    fit_r_squared = None
    if region.sum() >= 10:
        coefficients = np.polyfit(times[region], decay_db[region], 1)
        residual = decay_db[region] - np.polyval(coefficients, times[region])
        variance = np.sum((decay_db[region] - np.mean(decay_db[region])) ** 2)
        fit_r_squared = float(1 - np.sum(residual**2) / max(float(variance), 1e-30))
        if coefficients[0] < 0:
            rt60 = float(-60 / coefficients[0])
    tail_start = max(0, len(decay_power) - max(1, round(0.01 * sample_rate)))
    tail_energy_fraction = float(decay_power[tail_start:].sum() / cumulative[0])
    return {
        "rt60_t20_s": rt60,
        "t20_fit_r_squared": fit_r_squared,
        "drr_db": float(10 * np.log10(direct_energy / max(reverberant_energy, 1e-30))),
        "c50_db": float(10 * np.log10(max(early_energy, 1e-30) / max(late_energy, 1e-30))),
        "direct_peak_s": peak / sample_rate,
        "onset_s": onset / sample_rate,
        "duration_s": len(power) / sample_rate,
        "tail_10ms_energy_fraction": tail_energy_fraction,
        "potentially_truncated": tail_energy_fraction > 0.001,
    }


def match_rir_distribution(targets, candidates):
    fields = ("rt60_t20_s", "drr_db", "c50_db")

    def usable(row):
        return all(row.get(field) is not None and np.isfinite(row[field]) for field in fields)

    if not targets or not candidates or not all(usable(row) for row in targets):
        raise ValueError("Targets must have valid RT60, DRR and C50 measurements")
    candidates = [row for row in candidates if usable(row)]
    if not candidates:
        raise ValueError("No valid RIR candidates")
    target_values = np.array([[row[field] for field in fields] for row in targets])
    candidate_values = np.array([[row[field] for field in fields] for row in candidates])
    lower, upper = np.percentile(target_values, [25, 75], axis=0)
    scale = np.maximum(upper - lower, [0.05, 1.0, 1.0])
    assignments = []
    for row, values in zip(targets, target_values, strict=True):
        distance = np.sum(((candidate_values - values) / scale) ** 2, axis=1)
        selected = int(np.argmin(distance))
        assignments.append(
            {
                "target_id": row["id"],
                "candidate_id": candidates[selected]["id"],
                "squared_robust_distance": float(distance[selected]),
            }
        )
    return {"fields": fields, "scale": scale.tolist(), "assignments": assignments}


def audit_musan_noise(members, free_sound_license, sound_bible_license):
    if "All selected recordings were marked as in the Public Domain" not in free_sound_license:
        raise ValueError("Unrecognized MUSAN free-sound license")
    notices = {}
    for block in re.split(r"={10,}", sound_bible_license):
        identifiers = re.findall(r"^noise-sound-bible-\d{4}\s*$", block, re.MULTILINE)
        if not identifiers:
            continue
        if len(identifiers) != 1 or identifiers[0].strip() in notices:
            raise ValueError("Duplicate or ambiguous MUSAN notice")
        identifier = identifiers[0].strip()
        licenses = {value.strip() for value in re.findall(r"^License:\s*(.+)$", block, re.MULTILINE)}
        tier = "A" if len(licenses) == 1 and licenses <= {"Attribution 3.0", "Public Domain"} else "unverified"
        notices[identifier] = {"licenses": sorted(licenses), "notice": block.strip(), "tier": tier}
    rows = []
    for member in sorted(members):
        basename = member.rsplit("/", 1)[-1]
        if not basename.endswith(".wav"):
            continue
        identifier = basename[:-4]
        if re.fullmatch(r"noise-free-sound-\d{4}", identifier) and "/free-sound/" in member:
            notice = {"licenses": ["Public Domain"], "notice": free_sound_license.strip(), "tier": "A"}
        elif re.fullmatch(r"noise-sound-bible-\d{4}", identifier) and "/sound-bible/" in member:
            notice = notices.get(identifier, {"licenses": [], "notice": "", "tier": "unverified"})
        else:
            raise ValueError(f"Unexpected MUSAN noise member: {member}")
        rows.append({"id": identifier, "member": member, **notice, "approved_for_use": False})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate MUSAN noise member")
    return rows
