# Copyright 2026 Bo Ren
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
"""CNN longform windows preserve sentence identity, ordering and exact durations."""

import json
import sqlite3
from argparse import Namespace
from pathlib import Path

import pytest

from recipe.phimm.tools.prepare_cnn_longform import (
    GENERIC,
    RATE,
    Audit,
    cut_windows,
    distribution,
    prepare,
    sample,
    validate,
    validation_source,
)


def test_word_rate_audit_buckets_and_strict_thresholds():
    audit = Audit()
    rows = [utterance(index, duration) for index, duration in enumerate((5, 10, 30, 60, 90), 1)]
    for row, word_count in zip(rows, (4, 10, 150, 301, 1), strict=True):
        row["text"] = " ".join(["word"] * word_count)
    audit.add(sample(rows, "session", 0, []))
    result = audit.summary(None)["word_rate_audit"]
    assert {name: stats["count"] for name, stats in result["words_per_minute"].items()} == {
        "all": 5,
        "lt10s": 1,
        "10to30s": 1,
        "30to60s": 1,
        "60to90s": 2,
    }
    assert result["outliers"]["below60"]["utterances"] == 2
    assert result["outliers"]["below60"]["audio_seconds"] == 95
    assert result["outliers"]["below60"]["utterance_fraction"] == 0.4
    assert result["outliers"]["above300"]["utterances"] == 1
    assert result["outliers"]["above300"]["audio_seconds"] == 60
    assert result["words_per_minute"]["all"]["p1"] == pytest.approx(2 / 3)
    assert result["words_per_minute"]["all"]["p95"] == 300
    empty = Audit().summary(None)["word_rate_audit"]
    assert empty["words_per_minute"]["all"]["p5"] is None
    assert empty["outliers"]["above300"]["audio_duration_fraction"] == 0


def utterance(cue, duration=20, speaker="ALICE", episode="ENGLISH/show"):
    return {
        "utt_id": f"{episode}:{cue}",
        "episode_id": episode,
        "cue": cue,
        "start_ms": cue * 100000,
        "end_ms": cue * 100000 + round(duration * 1000),
        "audio_length": duration,
        "duration": duration,
        "speaker_name": speaker,
        "text": f"word{cue}",
        "lid": "ENGLISH",
        "audio_path": f"az://account/data/pack.audio:100:{cue}",
    }


def test_greedy_boundaries_and_tail_merge():
    rows = [utterance(cue, 20) for cue in range(1, 8)]
    windows, dropped = cut_windows(rows)
    assert [[row["cue"] for row in window] for window in windows] == [[1, 2, 3], [4, 5, 6, 7]]
    assert not dropped


def test_tail_cannot_merge_beyond_90_seconds():
    rows = [utterance(cue, duration) for cue, duration in enumerate([60, 40], 1)]
    windows, dropped = cut_windows(rows)
    assert len(windows) == 1
    assert [(reason, [row["cue"] for row in group]) for reason, group in dropped] == [("episode_tail", [2])]


def test_generic_sentence_is_a_hard_boundary():
    rows = [utterance(1, 60), utterance(2, 15, "ANNOUNCER"), utterance(3, 10), utterance(4, 10)]
    windows, dropped = cut_windows(rows)
    assert [[row["cue"] for row in window] for window in windows] == [[1]]
    assert [(reason, [row["cue"] for row in group]) for reason, group in dropped] == [("episode_tail", [3, 4])]


def test_generic_break_flushes_the_short_prefix():
    rows = [utterance(1, 20), utterance(2, 20, "UNIDENTIFIED FEMALE"), utterance(3, 60)]
    windows, dropped = cut_windows(rows)
    assert [[row["cue"] for row in window] for window in windows] == [[3]]
    assert dropped[0][0] == "generic_break_tail"


def test_generic_break_can_merge_tail_only_within_the_same_run():
    rows = [utterance(1, 60), utterance(2, 20), utterance(3, 1, "ANNOUNCER"), utterance(4, 10)]
    windows, dropped = cut_windows(rows)
    assert [[row["cue"] for row in window] for window in windows] == [[1, 2]]
    assert dropped[0][1] == [rows[-1]]


def test_oversized_utterance_and_unfillable_prefix_are_audited():
    rows = [utterance(cue, duration) for cue, duration in enumerate([40, 55, 95, 60], 1)]
    windows, dropped = cut_windows(rows)
    assert [[row["cue"] for row in window] for window in windows] == [[4]]
    assert [reason for reason, _ in dropped] == ["overflow_prefix", "oversized_break_tail", "oversized_utterance"]


def test_exact_sample_frames_do_not_change_boundaries():
    rows = [utterance(1, 59.9999375), utterance(2, 1 / RATE), utterance(3, 30)]
    windows, dropped = cut_windows(rows)
    assert windows == [rows]
    assert not dropped


def test_session_metadata_tracks_speaker_switches_and_cue_gaps():
    rows = [utterance(1, 20, "BOB"), utterance(4, 20, "ALICE"), utterance(5, 20, "BOB")]
    result = sample(rows, "session", 0, [(2, 2)])
    assert result["speaker"] == ["1", "2", "1"]
    assert result["speaker_names"] == ["BOB", "ALICE"]
    assert result["speaker_switches"] == 2
    assert result["audio_length"] == [20, 20, 20]
    assert result["n_segments"] == 3
    assert result["segment_reference_texts"] == [row["text"] for row in rows]
    assert result["audio_path"] == [row["audio_path"] for row in rows]
    assert json.loads(result["cue_breakpoints_json"][0])["source_missing_cue_count"] == 1
    window = sample(rows, "chunk60_90", 2, [])
    assert window["parent_audio_path"] != window["episode_id"]
    assert window["parent_audio_path"].endswith("window000002")


@pytest.mark.parametrize("name", ["ANNOUNCER", "UNIDENTIFIED MALE", "UNIDENTIFIED FEMALE", "CROWD", "Speaker 2"])
def test_generic_name_rule(name):
    assert GENERIC.search(name)


def test_named_speaker_is_kept():
    assert not GENERIC.search("ANDERSON COOPER")


@pytest.mark.parametrize(
    "key,value",
    [
        ("cue", None),
        ("audio_length", float("nan")),
        ("episode_id", "SPANISH/show"),
        ("audio_path", "pack.wav"),
        ("audio_length", 0.00001),
    ],
)
def test_invalid_source_fails_closed(key, value):
    row = utterance(1)
    row[key] = value
    with pytest.raises(ValueError):
        validate(row)


def test_end_to_end_sort_filter_partition_and_conservation(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = [
        utterance(4, 30),
        utterance(2, 5, "ANNOUNCER"),
        utterance(1),
        utterance(5, 30),
        utterance(1, 10, episode="ENGLISH/other"),
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = Namespace(
        source_file=source,
        output_dir=tmp_path / "output",
        database=tmp_path / "index.sqlite",
        expected_sha256=None,
        sample_limit=0,
        base_commit="test",
        decoder_max_audio_dur=30,
    )
    audit = prepare(args)
    assert audit["input_episodes"] == 2
    assert audit["skipped_generic_utterances"] == 1
    assert audit["skipped_generic_audio_seconds"] == 5
    assert audit["source_missing_cues"] == 1
    assert audit["datasets"]["session"]["total_audio_seconds"] == 90
    assert audit["datasets"]["chunk60_90"]["total_audio_seconds"] == 60
    assert audit["dropped_audio_seconds_by_reason"] == {"episode_tail": 10, "generic_break_tail": 20}
    assert audit["duration_conservation_verified"]
    sessions = [json.loads(line) for line in (args.output_dir / "session/en.jsonl").read_text().splitlines()]
    assert sessions[1]["cue_indices"] == [1, 4, 5]
    assert audit["datasets"]["session"]["samples_exceeding_limit_by_total_duration"] == 1
    assert audit["datasets"]["session"]["segments_exceeding_decoder_limit"] == 0
    assert distribution([])["p50"] is None


def test_duplicate_episode_cue_is_rejected(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text((json.dumps(utterance(1)) + "\n") * 2)
    args = Namespace(
        source_file=source,
        output_dir=tmp_path / "output",
        database=tmp_path / "index.sqlite",
        expected_sha256=None,
        sample_limit=0,
        base_commit="test",
        decoder_max_audio_dur=None,
    )
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        prepare(args)


def test_validation_config_keeps_speaker_fields_out_of_prompt():
    source = validation_source("session", "unused.jsonl")
    assert source["add_task_info"] == {"style": "verb", "language": "English", "lang_hint": True}
    assert {"speaker", "speaker_names", "audio_length"} <= set(source["post_process"]["verl_format"]["extra_keys"])
    assert source["post_process"]["add_field"]["fields"]["data_source"] == "cnn_session"


def test_long_utterances_are_excluded_from_session_and_listed(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in [utterance(1, 60), utterance(2, 91), utterance(3, 60)]))
    args = Namespace(
        source_file=source,
        output_dir=tmp_path / "output",
        database=tmp_path / "index.sqlite",
        expected_sha256=None,
        sample_limit=0,
        base_commit="test",
        decoder_max_audio_dur=None,
    )
    audit = prepare(args)
    session = json.loads((args.output_dir / "session/en.jsonl").read_text())
    excluded = json.loads((args.output_dir / "_excluded/utterances.jsonl").read_text())
    assert session["cue_indices"] == [1, 3]
    assert len(session["cue_breakpoints_json"]) == 1
    assert excluded["utt_id"] == "ENGLISH/show:2"
    assert audit["excluded_long_utterances_session"] == 1
    assert audit["excluded_long_audio_seconds_session"] == 91
    assert audit["datasets"]["session"]["total_audio_seconds"] == 120
    assert audit["datasets"]["chunk60_90"]["samples"] == 2
    assert audit["duration_conservation_verified"]


@pytest.mark.parametrize("kind", ["session", "chunk60_90"])
def test_eval_yaml_composes_with_unchanged_openlong_context(kind):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    repository = Path(__file__).resolve().parents[3]
    directory = repository / "plugins/phimm/src/recipe/phimm/config/v2611_dev/eval"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(
            config_name=f"eval_cnn_{kind}_reference_context",
            overrides=[f"hydra.searchpath=[file://{repository}/verl/trainer/config]"],
        )
        baseline = compose(
            config_name="eval_openlong_reference_context_zip",
            overrides=[f"hydra.searchpath=[file://{repository}/verl/trainer/config]"],
        )
    source = OmegaConf.to_container(config.data.val_data[0][0], resolve=True)
    assert source == validation_source(kind, source["jsonl_paths"])
    assert config.asr.context_aware == baseline.asr.context_aware
    assert config.data.max_audio_dur is None
    assert config.reward_map[f"cnn_{kind}"] == "val_openasr_en"
