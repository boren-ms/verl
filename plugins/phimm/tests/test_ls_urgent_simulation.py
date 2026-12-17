"""验证联合分布、16k适配和干声卷积等实验关键语义。"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import convolve

from recipe.phimm.tools.ls_urgent_simulate import effective_augmentation, make_plan, render_dry


def test_bandwidth_cap():
    for target in (16000, 22050, 24000, 32000, 44100):
        donor = {"augmentation": f"bandwidth_limitation-polyphase->{target}", "fs": 48000}
        assert effective_augmentation(donor, 16000) == {"kind": "none"}
    assert effective_augmentation({"augmentation": "bandwidth_limitation-scipy->8000", "fs": 48000}, 16000) == {
        "kind": "bandwidth_limitation",
        "method": "scipy",
        "low_fs": 8000,
    }


def test_joint_donors_are_atomic_and_shard_invariant():
    donors = [
        {"id": "d0", "noise_uid": "n0", "snr_dB": -3, "rir_uid": "r", "augmentation": "none", "fs": 48000},
        {
            "id": "d1",
            "noise_uid": "n1",
            "snr_dB": 7,
            "rir_uid": "none",
            "augmentation": "clipping(min=0.1,max=0.9)",
            "fs": 16000,
        },
    ]
    samples = [{"id": str(index)} for index in range(500)]
    arguments = (
        donors,
        [{"official_uid": f"n{i}", "candidate_id": f"c{i}", "category": "indoor"} for i in range(2)],
        [{"id": f"c{i}", "local_path": f"noise{i}.wav"} for i in range(2)],
        {"r": "rir.wav"},
        {"n0": "TUT", "n1": "WHAM"},
        {"offsets": {"TUT": -1.32, "WHAM": 1.5}},
        0,
    )
    plans = make_plan(samples, *arguments)
    assert plans == make_plan(samples[:173], *arguments) + make_plan(samples[173:], *arguments)
    assert plans[::-1] == make_plan(samples[::-1], *arguments)
    assert {row["donor_id"] for row in plans} == {"d0", "d1"}
    for plan in plans:
        donor = donors[int(plan["donor_id"][-1])]
        assert plan["noise_uid"] == donor["noise_uid"]
        assert plan["rir_uid"] == donor["rir_uid"]
        assert plan["donor_augmentation"] == donor["augmentation"]
        assert plan["snr_dB_original"] == donor["snr_dB"]
    assert plans != make_plan(samples, *arguments[:-1], 1)
    with pytest.raises(ValueError, match="重复"):
        make_plan(samples[:1] * 2, *arguments)


def test_dry_speech_full_rir_without_inverse(monkeypatch):
    speech = np.array([[0.2, 0.4, -0.3, 0.1, 0, 0]])
    rir = np.array([[1.0, 0.5, 0.2]])
    early = np.array([[1.0, 0, 0]])
    monkeypatch.setattr("recipe.phimm.tools.ls_urgent_simulate.read_asset", lambda path, rate: rir)
    official = SimpleNamespace(
        estimate_early_rir=lambda value, fs: early,
        add_reverberation=lambda audio, response: convolve(audio, response)[:, : audio.shape[-1]],
        mix_noise=lambda audio, noise, snr, rng: (audio, np.zeros_like(audio)),
    )
    plan = {"id": "s", "fs": 16000, "rir_path": "r", "noise_path": "n", "snr_dB": 0, "augmentation": {"kind": "none"}}
    noisy, reference, scale = render_dry(official, speech, plan, 0)
    np.testing.assert_allclose(noisy / scale, convolve(speech, rir)[:, : speech.shape[-1]])
    np.testing.assert_allclose(reference / scale, speech)
    plan["rir_path"] = None
    noisy, reference, scale = render_dry(official, speech, plan, 0)
    np.testing.assert_allclose(noisy, reference)
