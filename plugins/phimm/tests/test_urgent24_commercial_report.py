"""Partition-specific official denominators and frozen three-seed acceptance."""

import copy

import pytest

from recipe.phimm.tools.urgent24_commercial_report import markdown, report_partitions


def examples():
    meta = [
        {
            "id": f"fileid_{index}",
            "noise_uid": "tut_urban_acoustic_scenes_2018_eval_1",
            "rir_uid": "none" if index % 2 else "RWCP_1",
            "snr_dB": "5",
            "fs": "16000",
            "augmentation": "none",
        }
        for index in range(200)
    ]
    results = {row["id"]: {"n_err": 10, "n_ref": 100, "gts": ["same reference"]} for row in meta}
    holdout = {
        "sha256": "fixture",
        "partitions": {
            "dev": [row["id"] for row in meta[:100]],
            "test": [row["id"] for row in meta[100:]],
        },
    }
    return meta, results, holdout


def test_official_denominator_is_specific_to_partition_and_group():
    meta, results, holdout = examples()
    report = report_partitions(meta, [results] * 3, [results] * 3, holdout, [results] * 3)
    test = {row["group"]: row for row in report["partitions"]["test"]["groups"]}
    full = {row["group"]: row for row in report["partitions"]["full"]["groups"]}
    assert test["overall"]["A"] == 0.1
    assert full["overall"]["A"] == 0.0904467
    assert full["rir/present"]["A"] == 0.1
    assert test["overall"]["gain_1_minus_B_over_A"] == [0, 0, 0]
    assert test["rir/present"]["hard_gate"] is False
    assert report["partitions"]["test"]["all_seeds_pass"]
    assert not report["partitions"]["full"]["all_seeds_pass"]
    assert "item141 非商业参考" in markdown(report)


def test_report_rejects_leaked_or_incomplete_holdout_and_changed_references():
    meta, results, holdout = examples()
    invalid = copy.deepcopy(holdout)
    invalid["partitions"]["test"][0] = invalid["partitions"]["dev"][0]
    with pytest.raises(ValueError, match="disjoint"):
        report_partitions(meta, [results] * 3, [results] * 3, invalid)
    changed = copy.deepcopy(results)
    changed[meta[0]["id"]]["n_ref"] += 1
    with pytest.raises(ValueError, match="references changed"):
        report_partitions(meta, [results] * 3, [results, changed, results], holdout)
