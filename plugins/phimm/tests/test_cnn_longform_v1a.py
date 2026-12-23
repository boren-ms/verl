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
"""CNN regrouping preserves original words, boundaries and exact audio frames."""

import json
from pathlib import Path

import pytest

from recipe.phimm.tools.prepare_cnn_longform import sample
from recipe.phimm.tools.prepare_cnn_longform_v1a import (
    RATE,
    assign_words,
    encoded,
    parts,
    prepare,
    regroup,
    selector,
    source_digest,
    source_utterances,
    validation_source,
    word_rate_summary,
)


def parent(durations, cues=None, gaps=()):
    rows = []
    for index, duration in enumerate(durations):
        cue = cues[index] if cues else index + 1
        rows.append(
            dict(
                utt_id=f"episode:{cue}",
                episode_id="ENGLISH/show",
                cue=cue,
                start_ms=cue * 100000,
                end_ms=cue * 100000 + round(duration * 1000),
                audio_length=duration,
                speaker_name="Alice" if index % 2 == 0 else "Bob",
                text=f"Original{cue}, one two three four five!",
                audio_path=f"pack.audio:100:{cue}",
            )
        )
    return sample(rows, "session", 0, gaps)


def alignment(utterance):
    words = utterance["text"].split()
    step = utterance["audio_length"] / len(words)
    return dict(
        utt_id=utterance["utt_id"],
        source_sha256=source_digest(utterance),
        unit_counts=[1] * len(words),
        words=[dict(start=index * step, end=(index + 1) * step) for index in range(len(words))],
    )


@pytest.mark.parametrize("duration,count", [(40.001, 2), (44.999, 2), (45, 2), (61, 2), (75, 2), (90, 3)])
def test_equal_split_boundaries_and_original_words(duration, count):
    utterance = next(source_utterances(parent([duration])))
    units = parts(utterance, alignment(utterance))
    assert len(units) == count
    assert sum(unit["frames"] for unit in units) == round(duration * RATE)
    assert all(20 * RATE <= unit["frames"] <= 40 * RATE for unit in units)
    assert " ".join(unit["text"] for unit in units) == utterance["text"]
    assert all("#" in unit["audio_path"] for unit in units)


@pytest.mark.parametrize("frame", [1, 320001, 373334, 600001, 1439999])
def test_selector_reproduces_exact_frame_index(frame):
    assert int(float(selector(frame)) * RATE) == frame


def test_midpoint_assignment_keeps_punctuation_and_zero_duration_units():
    spans = [dict(start=0, end=0), dict(start=10, end=30), dict(start=30, end=50)]
    result = assign_words("Hello, -- across world!", spans, [1, 0, 1, 1], [0, 20 * RATE, 60 * RATE])
    assert result == ["Hello, --", "across world!"]


def test_empty_segment_and_optional_quality_policy():
    with pytest.raises(ValueError, match="alignment_empty_segment"):
        assign_words("only", [dict(start=0, end=1)], [1], [0, 20 * RATE, 60 * RATE])
    with pytest.raises(ValueError, match="alignment_segment_above_max_wpm"):
        assign_words(
            "one two",
            [dict(start=0, end=1), dict(start=30, end=31)],
            [1, 1],
            [0, 20 * RATE, 60 * RATE],
            max_segment_wpm=1,
        )


@pytest.mark.parametrize("gaps,expected", [([], 2), ([(2, 2)], 1)])
def test_exclusion_break_is_hard_but_missing_cue_is_not(gaps, expected):
    result, rejected = regroup(parent([15, 15], cues=[1, 3], gaps=gaps), {})
    assert not rejected
    assert result["n_segments"] == expected


def test_tail_merge_and_cross_speaker_provenance():
    result, rejected = regroup(parent([20, 20, 5]), {})
    assert not rejected
    assert result["audio_length"] == [45]
    assert len(json.loads(result["segment_provenance_json"][0])) == 3
    assert result["speaker"] == [["1", "2", "1"]]
    assert result["speaker_switches"] == 2
    assert result["text"] == " ".join(result["segment_reference_texts"])


def test_alignment_failure_splits_runs_and_preserves_survivor_speaker_mapping():
    original = parent([15, 60, 15])
    result, rejected = regroup(original, {})
    assert result["audio_length"] == [15, 15]
    assert result["speaker_names"] == ["Alice"]
    assert rejected[0]["reason"] == "alignment_missing"
    assert result["total_audio_length"] + rejected[0]["audio_length"] == original["total_audio_length"]


def test_mixed_slice_and_sentence_join_keeps_offsets():
    original = parent([61, 5])
    long = next(source_utterances(original))
    result, rejected = regroup(original, {long["utt_id"]: alignment(long)})
    assert not rejected
    assert result["audio_length"] == [30.5, 35.5]
    assert "#" in result["audio_path"][1] and ";" in result["audio_path"][1]
    metadata = json.loads(result["segment_provenance_json"][1])
    assert metadata[0]["source_offset_start"] == 30.5
    assert metadata[1]["start"] == 30.5
    assert metadata[1]["end"] == 35.5


def test_prepare_duration_conservation_and_window_reduction(tmp_path):
    original = parent([60, 10])
    source = tmp_path / "input"
    for kind in ("session", "chunk60_90"):
        (source / kind).mkdir(parents=True)
        (source / kind / "en.jsonl").write_text(encoded(original) + "\n")
    alignments = tmp_path / "alignments.jsonl"
    alignments.write_text("")
    audit = prepare(source, alignments, tmp_path / "output", "base")
    for summary in audit["datasets"].values():
        assert summary["duration_conservation_passed"]
        assert summary["excluded_alignment_audio_seconds"] == 60
        assert summary["audio_seconds"] == 10
        assert summary["samples_below60"] == 1
        assert summary["segment_word_rate_audit"]["below60_segments"] == 1
        assert summary["segment_word_rate_audit"]["words_per_minute"]["p50"] == 36
        assert summary["aligned_split_word_rate_audit"]["words_per_minute"]["count"] == 0


def test_aligned_split_word_rate_audit_does_not_filter_low_word_rates(tmp_path):
    original = parent([61])
    source = tmp_path / "input"
    for kind in ("session", "chunk60_90"):
        (source / kind).mkdir(parents=True)
        (source / kind / "en.jsonl").write_text(encoded(original) + "\n")
    alignments = tmp_path / "alignments.jsonl"
    alignments.write_text(encoded(alignment(next(source_utterances(original)))) + "\n")
    audit = prepare(source, alignments, tmp_path / "output", "base")
    for summary in audit["datasets"].values():
        assert summary["audio_seconds"] == 61
        assert summary["excluded_alignment_audio_seconds"] == 0
        assert summary["aligned_split_word_rate_audit"]["below60_segments"] == 2
        assert not summary["aligned_split_word_rate_audit"]["filtering_enabled"]
        assert not summary["aligned_split_word_rate_audit"]["minimum_aligned_split_filtering_enabled"]
        assert not summary["aligned_split_word_rate_audit"]["maximum_alignment_segment_filtering_enabled"]


@pytest.mark.parametrize("maximum,minimum", [(None, None), (300, None), (None, 20), (300, 20)])
def test_word_rate_audit_filter_flags_cover_independent_thresholds(maximum, minimum):
    summary = word_rate_summary([10, 100, 400], maximum, minimum)
    assert summary["filtering_enabled"] == (maximum is not None or minimum is not None)
    assert summary["maximum_alignment_segment_filtering_enabled"] == (maximum is not None)
    assert summary["minimum_aligned_split_filtering_enabled"] == (minimum is not None)


def test_alignment_identity_does_not_depend_on_parent_local_speaker_label():
    original = next(source_utterances(parent([61])))
    source_alignment = alignment(original)
    original["speaker"] = "27"
    assert len(parts(original, source_alignment)) == 2


def test_low_wpm_slice_removal_keeps_other_slice_and_joins_across_gap():
    original = parent([5, 61, 4])
    original["segment_reference_texts"][1] = " ".join(f"Word{index}," for index in range(12))
    utterance = list(source_utterances(original))[1]
    aligned = dict(
        utt_id=utterance["utt_id"],
        source_sha256=source_digest(utterance),
        words=[dict(start=1, end=2)] + [dict(start=31 + index * 2, end=32 + index * 2) for index in range(11)],
        unit_counts=[1] * 12,
    )
    removed = []
    result, rejected = regroup(
        original, {utterance["utt_id"]: aligned}, min_aligned_split_wpm=20, excluded_slices=removed
    )
    assert not rejected
    assert result["audio_length"] == [39.5]
    assert len(removed) == 1
    assert removed[0]["source_offset_start"] == 0
    assert removed[0]["source_offset_end"] == 30.5
    assert removed[0]["text"] == "Word0,"
    assert "Word0," not in result["text"]
    assert result["text"] == " ".join(result["segment_reference_texts"])
    assert result["cue_breakpoints_json"] == original["cue_breakpoints_json"]
    assert result["total_audio_length"] + removed[0]["audio_length"] == original["total_audio_length"]
    assert "#30.5:61.0;" in result["audio_path"][0]


def test_all_low_wpm_slices_removed_without_breaking_short_neighbors(tmp_path):
    original = parent([5, 61, 4])
    utterance = list(source_utterances(original))[1]
    aligned = alignment(utterance)
    removed = []
    result, rejected = regroup(
        original, {utterance["utt_id"]: aligned}, min_aligned_split_wpm=20, excluded_slices=removed
    )
    assert not rejected
    assert len(removed) == 2
    assert result["audio_length"] == [9]
    source = tmp_path / "input"
    for kind in ("session", "chunk60_90"):
        (source / kind).mkdir(parents=True)
        (source / kind / "en.jsonl").write_text(encoded(original) + "\n")
    alignments = tmp_path / "alignments.jsonl"
    alignments.write_text(encoded(aligned) + "\n")
    audit = prepare(source, alignments, tmp_path / "output", "base", min_aligned_split_wpm=20, release_status="v1a")
    assert audit["release_status"] == "v1a"
    for kind, summary in audit["datasets"].items():
        assert summary["duration_conservation_passed"]
        assert summary["audio_seconds"] == 9
        assert summary["excluded_alignment_audio_seconds"] == 0
        assert summary["excluded_low_wpm_slices"] == 2
        assert summary["excluded_low_wpm_slice_audio_seconds"] == 61
        for key in ("segment_word_rate_audit", "aligned_split_word_rate_audit"):
            assert summary[key]["filtering_enabled"]
            assert summary[key]["minimum_aligned_split_filtering_enabled"]
            assert not summary[key]["maximum_alignment_segment_filtering_enabled"]
        assert summary["segment_word_rate_audit"]["statistics_stage"] == "final_regrouped_segments"
        assert summary["aligned_split_word_rate_audit"]["statistics_stage"] == "before_minimum_aligned_split_filter"
        assert summary["samples_below20"] == 1
        assert len((tmp_path / "output" / kind / "excluded_low_wpm_slices.jsonl").read_text().splitlines()) == 2


def test_low_wpm_slice_threshold_is_strict_and_does_not_filter_short_sentences():
    original = parent([60, 10])
    original["segment_reference_texts"] = [" ".join(f"Word{index}" for index in range(20)), "Short"]
    utterance = next(source_utterances(original))
    aligned = alignment(utterance)
    removed = []
    result, rejected = regroup(
        original, {utterance["utt_id"]: aligned}, min_aligned_split_wpm=20, excluded_slices=removed
    )
    assert not rejected and not removed
    assert result["total_audio_length"] == 70
    assert result["segment_reference_texts"][-1].endswith("Short")


@pytest.mark.parametrize("kind", ["session", "chunk60_90"])
def test_v1a_config_inherits_opt_base_without_context_override(kind):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    repository = Path(__file__).resolve().parents[3]
    directory = repository / "plugins/phimm/src/recipe/phimm/config/v2611_dev/eval"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(
            config_name=f"eval_cnn_{kind}_v1a",
            overrides=[f"hydra.searchpath=[file://{repository}/verl/trainer/config]"],
        )
        baseline = compose(
            config_name="../opt_base", overrides=[f"hydra.searchpath=[file://{repository}/verl/trainer/config]"]
        )
    assert config.asr.context_aware == baseline.asr.context_aware
    assert config.asr.context_aware.enable is False
    assert config.asr.context_aware.validation_source is None
    assert config.data.val_batch_size == 512
    assert config.actor_rollout_ref.rollout.max_num_seqs == 128
    assert config.actor_rollout_ref.rollout.max_num_batched_tokens == 32 * config.data.max_model_length
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode == 3
    assert config.actor_rollout_ref.actor.fsdp_config.param_offload is False
    source = OmegaConf.to_container(config.data.val_data[0], resolve=True)
    assert source == validation_source(kind, source[0]["jsonl_paths"])


def test_cnn_aligner_uses_segcredit_bounded_call(monkeypatch):
    from recipe.phimm.tools import align_cnn_longform

    aligner, audio, expected = object(), object(), object()
    calls = []

    def bounded(model, waveforms, texts, languages):
        calls.append((model, waveforms, texts, languages))
        return [expected]

    monkeypatch.setattr(align_cnn_longform, "duration_bounded_align", bounded)
    assert align_cnn_longform.align_words(aligner, audio, RATE, "Original, text!") is expected
    assert calls == [(aligner, [(audio, RATE)], ["Original, text!"], ["English"])]
    assert align_cnn_longform.TIMESTAMP_POLICY == "duration_bounded_logit_argmax"


def test_repair_deduplicates_both_datasets_and_keeps_source_names(tmp_path):
    from recipe.phimm.tools.prepare_cnn_repair import prepare as repair

    original = parent([60, 60])
    sources = list(source_utterances(original))
    source = tmp_path / "input"
    for kind in ("session", "chunk60_90"):
        (source / kind).mkdir(parents=True)
        (source / kind / "en.jsonl").write_text(encoded(original) + "\n")
    (source / "_excluded").mkdir()
    (source / "_excluded/utterances.jsonl").write_text(
        encoded(dict(sources[0], utt_id="gt90", cue=3, audio_length=301, speaker_name="Alice")) + "\n"
    )
    journal = tmp_path / "alignment.jsonl"
    journal.write_text(
        encoded(dict(utt_id=sources[0]["utt_id"], error="alignment_empty_segment"))
        + "\n"
        + encoded(alignment(sources[1]))
        + "\n"
    )
    release = tmp_path / "release"
    audit = prepare(source, journal, release, "base", min_aligned_split_wpm=20, release_status="v1a.1")
    assert audit["release_status"] == "v1a.1" and "正式版 v1a.1" in audit["usage"]
    summary = repair(source, journal, release, expected_gt90_count=1)
    rows = [json.loads(line) for line in (release / "_repair/to_fix.jsonl").read_text().splitlines()]
    assert summary["utterances"] == len(rows) == 3
    assert summary["removed_slice_seconds"] == 60
    removed = next(row for row in rows if row["reason"] == "low_wpm_slice")
    assert removed["speaker_name"] == "Bob"
    assert len(removed["removed_ranges"]) == 2
    assert removed["audio_path"] == sources[1]["audio_path"] and "#" not in removed["audio_path"]
    assert all("removed_ranges" not in row for row in rows if row["reason"] != "low_wpm_slice")
    assert all(
        summary["by_reason"][reason]["utterances"] == 1
        for reason in ("gt90s_over_aligner_limit", "alignment_empty", "low_wpm_slice")
    )


def test_gt90_empty_and_low_slices_keep_other_slices_and_append_windows(tmp_path):
    from recipe.phimm.tools.prepare_cnn_longform_v1a import gt90_sources
    from recipe.phimm.tools.prepare_cnn_repair import prepare as repair

    original = parent([10])
    source = tmp_path / "input"
    for kind in ("session", "chunk60_90"):
        (source / kind).mkdir(parents=True)
        (source / kind / "en.jsonl").write_text(encoded(original) + "\n")
    raw = dict(
        next(source_utterances(original)),
        utt_id="gt90",
        cue=2,
        audio_length=120,
        speaker_name="Bob",
        text=" ".join(f"Word{i}," for i in range(36)),
    )
    over = dict(raw, utt_id="over300", cue=3, audio_length=301)
    (source / "_excluded").mkdir()
    (source / "_excluded/utterances.jsonl").write_text(encoded(raw) + "\n" + encoded(over) + "\n")
    utterance = next(gt90_sources(source))
    spans = [dict(start=1 + i, end=1 + i) for i in range(12)]
    spans += [dict(start=35, end=35)]
    spans += [dict(start=61 + i, end=61 + i) for i in range(23)]
    aligned = dict(utt_id="gt90", source_sha256=source_digest(utterance), unit_counts=[1] * 36, words=spans)
    journal = tmp_path / "alignment.jsonl"
    journal.write_text(encoded(aligned) + "\n")
    root = tmp_path / "release"
    audit = prepare(source, journal, root, "base", min_aligned_split_wpm=20, release_status="v1a.1")
    for kind, stats in audit["datasets"].items():
        assert stats["duration_conservation_passed"] and stats["audio_seconds"] == 70
        assert stats["gt90_retained_slices"] == 2
        assert stats["gt90s_empty_slice"] == stats["gt90s_low_wpm_slice"] == 1
        assert stats["excluded_gt90_empty_slice_audio_seconds"] == 30
        assert stats["excluded_low_wpm_slice_audio_seconds"] == 30
        examples = [json.loads(line) for line in (root / kind / "examples.jsonl").read_text().splitlines()]
        assert any("gt90" in ids for row in examples for ids in row["source_utt_ids"])
    chunk = [json.loads(line) for line in (root / "chunk60_90/en.jsonl").read_text().splitlines()]
    assert chunk[0]["id"] == original["id"]
    assert "/gt90_cue000002/window000000" in chunk[1]["id"] and chunk[1]["total_audio_length"] == 60
    assert audit["datasets"]["chunk60_90"]["gt90_additional_windows"] == 1
    summary = repair(source, journal, root, expected_gt90_count=2)
    assert summary["rows"] == 3 and summary["utterances"] == summary["unique_source_utterances"] == 2
    assert summary["removed_slice_seconds"] == 60
    assert all(
        summary["by_reason"][reason]["utterances"] == 1
        for reason in ("gt90s_empty_slice", "gt90s_low_wpm_slice", "gt90s_over_aligner_limit")
    )


def test_gt90_allows_empty_but_rejects_invalid_timestamps():
    source = next(source_utterances(parent([120])))
    aligned = alignment(source)
    aligned["words"] = [dict(start=1, end=1) for _ in aligned["words"]]
    units = parts(source, aligned)
    assert [bool(unit["text"]) for unit in units] == [True, False, False, False]
    aligned["words"][-1] = dict(start=121, end=121)
    with pytest.raises(ValueError, match="alignment_invalid_word_interval"):
        parts(source, aligned)


def test_gt90_additional_windows_preserve_short_tail_and_frames():
    from recipe.phimm.tools.prepare_cnn_longform_v1a import additional_windows

    original = parent([204])
    original["segment_reference_texts"] = [" ".join(f"Word{i}" for i in range(14))]
    source = next(source_utterances(original))
    row, rejected = regroup(original, {source["utt_id"]: alignment(source)})
    assert not rejected
    windows = list(additional_windows(row))
    assert len(windows) == 3 and windows[-1]["total_audio_length"] < 60
    assert sum(round(row["total_audio_length"] * RATE) for row in windows) == 204 * RATE
    assert len({row["id"] for row in windows}) == 3
