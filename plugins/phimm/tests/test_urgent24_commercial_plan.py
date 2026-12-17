"""Signal-only nearest-neighbor and reference-identity planning tests."""

import copy

import pytest

from recipe.phimm.tools.urgent24_commercial_noise import METRICS
from recipe.phimm.tools.urgent24_commercial_plan import match_noise, plan_variant


def statistic(identifier, fraction=0.0):
    result = dict(zip(METRICS, [fraction, 1000.0, 0.02, 1.0, 0.7], strict=True))
    return {"id": identifier, "local_path": identifier + ".wav", "category": "urban", **result}


def test_noise_matching_uses_official_uid_and_preserves_signal_priority():
    target = statistic("target")
    target["uid"] = target.pop("id")
    candidates = [statistic("exact"), statistic("speech", 0.2)]
    result = match_noise([target], candidates)
    options = result["matches"]["target"]
    assert options[0]["candidate_id"] == "exact"
    assert options[0]["probability"] > 0.99
    assert sum(row["probability"] for row in options) == pytest.approx(1.0)
    target["WER"] = 999
    assert result == match_noise([target], candidates)
    with pytest.raises(ValueError, match="nonempty"):
        match_noise([], candidates)


def test_commercial_plan_keeps_original_reference_inverse_separate():
    rows = [
        {
            "id": "fileid_1",
            "noise_uid": "tut_urban_acoustic_scenes_2018_eval_1",
            "snr_dB": "5",
            "rir_uid": "RWCP_1",
            "fs": "16000",
            "augmentation": "none",
        }
    ]
    original = copy.deepcopy(rows)
    targets = [statistic(rows[0]["noise_uid"])]
    candidates = [statistic("candidate")]
    matching = match_noise(targets, candidates)
    planned, paths, selection = plan_variant(rows, matching, candidates, {"RWCP_1": "donor.wav"}, 0, {"urban": 1}, {})
    assert rows == original
    assert planned[0]["reference_rir_uid"] == "RWCP_1"
    assert planned[0]["rir_uid"] == "commercial_RWCP_1"
    assert planned[0]["snr_dB"] == "6.0"
    assert paths[rows[0]["noise_uid"]] == "candidate.wav"
    assert selection[0]["candidate_id"] == "candidate"
    assert planned == plan_variant(rows, matching, candidates, {"RWCP_1": "donor.wav"}, 0, {"urban": 1}, {})[0]
    with pytest.raises(ValueError, match="weights"):
        plan_variant(rows, matching, candidates, {"RWCP_1": "donor.wav"}, 0, {}, {"urban": -1})
