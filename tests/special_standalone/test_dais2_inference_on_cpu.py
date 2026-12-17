# Copyright 2026 Individual Contributor: Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only planning, coverage and command regression tests, without gated data."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.dais2_inference.prepare import (
    DATASET_REVISION,
    LANGUAGES,
    balanced_shards,
    load_manifests,
    prepare,
    write_jsonl,
)
from scripts.dais2_inference.score import adapt, read_records, scoring_commands
from scripts.dais2_inference.summarize import add_means_ranks_gains, gain, leaderboard_rows, official_rows


def manifests_fixture(root):
    """Use synthetic non-audio records for all public language codes."""
    for language in LANGUAGES:
        write_jsonl(
            root / f"public-{language}.jsonl",
            [
                {
                    "id": f"synthetic-{language}-{index}",
                    "language": language,
                    "duration": 2.0 + index,
                    "dataset_revision": DATASET_REVISION,
                    "audio_sha256": "a" * 64,
                    "data_source": "dais2-public",
                    "version": "v1",
                    "text": "synthetic words",
                }
                for index in range(2)
            ],
        )


def test_plan_has_all_groups_repeats_and_languages(tmp_path):
    source = tmp_path / "manifests"
    manifests_fixture(source)
    output = tmp_path / "plan"
    plan = prepare(
        source, Path("/node/audio"), Path("/node/models"), output, Path("/node/runs"), expected_recordings=42
    )
    assert plan["gpu_allocation_confirmed"] is False
    assert plan["audio_verified_locally"] is False
    assert plan["model_provenance_verified"] is False
    assert plan["recordings"] == 42
    assert len(plan["tasks"]) == 64
    for system in ("M0", "PX", "R-win", "B0"):
        for repeat in (1, 2):
            selected = [task for task in plan["tasks"] if task["system"] == system and task["repeat"] == repeat]
            assert sum(task["recordings"] for task in selected) == 42
            files = []
            for task in selected:
                worker = task["worker"]
                files.append(output / system / f"r{repeat}" / f"w{worker}" / "manifest.jsonl")
            rows = read_records(files)
            assert len(rows) == 42
            assert {row["language"] for row in rows.values()} == set(LANGUAGES)
    moss = next(task for task in plan["tasks"] if task["system"] == "M0")
    assert moss["argv"][moss["argv"].index("--mode") + 1] == "m1"
    assert int(moss["argv"][moss["argv"].index("--window-seconds") + 1]) > 3
    baseline = next(task for task in plan["tasks"] if task["system"] == "B0")
    assert "--loop-recovery" in baseline["argv"]
    assert "--acoustic-mean" in baseline["argv"]
    assert "--loop-progress-reset" not in baseline["argv"]
    assert "vllm" not in baseline["argv"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_revision", "b" * 40),
        ("language", "xx"),
        ("duration", 0),
        ("duration", float("inf")),
        ("id", "../escape"),
        ("audio_sha256", "missing"),
    ],
)
def test_manifest_validation_fails_closed(tmp_path, field, value):
    manifests_fixture(tmp_path)
    source = tmp_path / "public-ar.jsonl"
    rows = list(read_records([source]).values())
    rows[0][field] = value
    write_jsonl(source, rows)
    with pytest.raises(ValueError):
        load_manifests(tmp_path, tmp_path / "audio")


def test_audio_verification_requires_real_files(tmp_path):
    manifests_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_manifests(tmp_path, tmp_path / "audio", verify_audio=True)


def test_shards_are_complete_reproducible_and_change_composition():
    rows = [{"id": str(index), "duration": index + 1} for index in range(100)]
    first = balanced_shards(rows, 1)
    assert first == balanced_shards(rows, 1)
    assert first != balanced_shards(rows, 2)
    assert len({row["id"] for shard in first for row in shard}) == 100


def test_adapt_explicit_failure_cannot_disappear(tmp_path):
    manifests = {
        "synthetic-ok": {"language": "en", "audio_path": "/audio/ok.wav"},
        "synthetic-fail": {"language": "en", "audio_path": "/audio/fail.wav"},
    }
    details = {
        "synthetic-ok": {"id": "synthetic-ok", "raw_response": "[]"},
        "synthetic-fail": {"id": "synthetic-fail", "status": "failed"},
    }
    parser = SimpleNamespace(parse_row=lambda row: ([], None), hypothesis_rttm_lines=lambda rows: [])
    summary = adapt(manifests, details, tmp_path, parser)
    assert summary == {"en": {"recordings": 2, "failed": 1}}
    sidecar = read_records([tmp_path / "en/hypothesis.jsonl"])
    assert sidecar["synthetic-fail"]["status"] == "failed"
    assert "text_segments" not in sidecar["synthetic-fail"]
    assert sidecar["synthetic-ok"]["status"] == "ok"
    with pytest.raises(ValueError, match="exactly cover"):
        adapt(manifests, {"synthetic-ok": details["synthetic-ok"]}, tmp_path / "other", parser)


def test_scoring_raw_and_p1_are_separate_and_cpu_only():
    commands = scoring_commands(Path("/prepared"), Path("/scores"), Path("/runtime"), Path("/qwen"), LANGUAGES)
    assert len(commands) == 6 * 21
    for language in LANGUAGES:
        selected = [command for command in commands if command["language"] == language]
        assert len(selected) == 6
        assert {command.get("variant") for command in selected if command["stage"] == "official"} == {"raw", "P1"}
        p1 = next(command["argv"] for command in selected if command["stage"] == "P1")
        assert p1[p1.index("--min-sil") + 1] == "0.3"
        assert p1[p1.index("--device") + 1] == "cpu"
    assert all("vibevoice_asr.decode" not in command.get("argv", []) for command in commands)


def test_duplicate_generations_rejected(tmp_path):
    source = tmp_path / "details.jsonl"
    source.write_text(json.dumps({"id": "duplicate"}) + "\n" + json.dumps({"id": "duplicate"}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_records([source])


def test_p1_adaptation_has_no_extra_language_directory(tmp_path):
    manifests = {"synthetic": {"language": "en", "audio_path": "/audio/synthetic.wav"}}
    details = {"synthetic": {"id": "synthetic", "status": "failed"}}
    parser = SimpleNamespace(hypothesis_rttm_lines=lambda rows: [])
    adapt(manifests, details, tmp_path / "en/P1", parser, single_language=True)
    assert (tmp_path / "en/P1/hypothesis.jsonl").is_file()
    assert not (tmp_path / "en/P1/en").exists()


def summary_fixture():
    rows = []
    for system, errors in (("B0", 40), ("M0", 30), ("PX", 20), ("R-win", 10)):
        for repeat in (1, 2):
            for variant in ("raw", "P1"):
                rows.append(
                    dict(
                        source="local",
                        system=system,
                        repeat=repeat,
                        variant=variant,
                        protocol="official",
                        language="en",
                        overlap_bucket="all",
                        metric="DER_c0_all",
                        value=errors / 100,
                        numerator=errors,
                        denominator=100,
                        recordings=1,
                    )
                )
    rows.append(
        dict(
            source="public",
            system="public-system",
            repeat="public",
            variant="raw",
            protocol="official",
            language="en",
            overlap_bucket="all",
            metric="DER_c0_all",
            value=0.25,
        )
    )
    return rows


def test_gain_definition_zero_and_missing():
    assert gain(0.4, 0.1) == pytest.approx(0.75)
    assert gain(0.2, 0.1) == pytest.approx(0.5)
    assert gain(0, 0.1) is None
    assert gain(None, 0.1) is None


def test_rank_only_raw_means_and_matched_gains():
    rows = add_means_ranks_gains(summary_fixture())
    selected = next(
        row for row in rows if row["system"] == "R-win" and row["repeat"] == "mean" and row["variant"] == "raw"
    )
    assert selected["rank"] == 1
    assert selected["gain_vs_B0"] == pytest.approx(0.75)
    assert selected["gain_vs_PX"] == pytest.approx(0.5)
    assert next(row for row in rows if row["source"] == "public")["rank"] == 3
    assert all("rank" not in row for row in rows if row["variant"] == "P1" or row["repeat"] in {1, 2})


def test_mean_rejects_missing_repeat_or_unequal_coverage():
    rows = summary_fixture()
    with pytest.raises(ValueError, match="both repeats"):
        add_means_ranks_gains(rows[1:])
    rows[0]["denominator"] = 101
    with pytest.raises(ValueError, match="coverage differs"):
        add_means_ranks_gains(rows)


def test_mean_accepts_float_roundoff_in_reference_duration():
    rows = summary_fixture()
    rows[0]["denominator"] = 3973154.1029999987
    rows[2]["denominator"] = 3973154.102999999
    result = add_means_ranks_gains(rows)
    assert len([row for row in result if row["repeat"] == "mean"]) == 8


def test_mean_rejects_different_recording_count():
    rows = summary_fixture()
    rows[0]["recordings"] = 2
    with pytest.raises(ValueError, match="coverage differs"):
        add_means_ranks_gains(rows)


def test_mean_rejects_materially_different_reference_duration():
    rows = summary_fixture()
    rows[0]["denominator"] += 0.0001
    with pytest.raises(ValueError, match="coverage differs"):
        add_means_ranks_gains(rows)


def test_official_multilingual_weighting_and_cp_unit_separation(tmp_path):
    metadata = {}
    for index, language in enumerate(LANGUAGES, 1):
        identifier = "synthetic-" + language
        metadata[identifier] = {"language": language, "overlap_type": "low"}
        metric = "cpcer" if language in {"zh", "ja", "ko", "th"} else "cpser" if language == "vi" else "cpwer"
        content = {
            "records": [
                {
                    "id": identifier,
                    "metrics": {
                        "der_forced": {"numerator": index, "denominator": index * index},
                        metric: {"numerator": 1, "denominator": 4},
                    },
                }
            ]
        }
        destination = tmp_path / language / "official.raw.json"
        destination.parent.mkdir()
        destination.write_text(json.dumps(content))
    rows = official_rows(tmp_path, "B0", 1, "raw", metadata)
    overall = {row["metric"]: row for row in rows if row["language"] == "overall" and row["overlap_bucket"] == "all"}
    assert overall["DER_c0_all"]["value"] == pytest.approx(
        sum(range(1, 22)) / sum(index * index for index in range(1, 22))
    )
    assert {key for key in overall if key.startswith("cp")} == {"cpWER", "cpCER", "cpSER"}
    assert overall["cpCER"]["recordings"] == 4
    assert overall["cpSER"]["recordings"] == 1
    assert overall["cpWER"]["recordings"] == 16


def test_public_units_and_missing_cells(tmp_path):
    source = tmp_path / "public.csv"
    source.write_text(
        "model,name,language,channel,overlap_bucket,der,cpwer,cpcer,sca,mae\nsynthetic,Synthetic,vi,mono,all,20,30,,100,0\n"
    )
    rows = leaderboard_rows(source)
    assert {row["metric"] for row in rows} == {"DER_c0_all", "cpSER", "SCA", "MAE"}
    assert next(row for row in rows if row["metric"] == "cpSER")["value"] == pytest.approx(0.3)
