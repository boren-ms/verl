"""CPU coverage of v2 data export and configurable R-win scoring."""

import ast
import copy
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.memory import MemoryConfig, SessionMemory
from vibevoice_asr.moss.rl_data import FIELDS, convert_row, export, validate_row
from vibevoice_asr.moss.rl_score import (
    RewardConfig,
    WindowOutput,
    language_tokens,
    reference_items,
    score_span,
    score_trajectory,
    trajectory_reward,
)


@pytest.fixture
def legacy():
    return {
        "traj_id": "ami_train:ES2006c:w001k2",
        "data_source": "ami_train",
        "session": "ES2006c",
        "windows": [[90.0, 90.0], [180.0, 90.0]],
        "audio_path": "/old/ES2006c.wav",
        "ref_words": [[90.4, 91.0, "<SPK2>", "hello"], [91.5, 92.0, "SPK1", "world"]],
        "ref_segments": [[90.4, 91.0, "<SPK2>"], [91.5, 92.0, "SPK1"]],
        "state": {"bank": {"S01": {}}, "next_global": 2},
    }


@pytest.fixture
def session():
    return {"audio_path": "az://test/audio/ES2006c.wav", "duration": 360.0, "language": "English"}


def test_export_contract_and_relative_times(legacy, session):
    row = convert_row(legacy, session)
    assert set(row) == FIELDS
    assert row["audio_path"] == ["az://test/audio/ES2006c.wav#25%:50%", "az://test/audio/ES2006c.wav#50%:75%"]
    assert row["audio_length"] == 180.0 and row["offset"] == 90.0
    assert row["segments"][0]["start"] == pytest.approx(0.4)
    assert row["segments"][0]["speaker"] == "S01"
    assert row["speaker_map"] == {"S01": "SPK2", "S02": "SPK1"}
    assert row["text"] == "[0.40][S01]hello[1.00][1.50][S02]world[2.00]"
    assert "state" not in row and "ref_segments" not in row


def test_export_receipt_counts_and_sha(tmp_path, legacy, session):
    source, target = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    source.write_text(json.dumps(legacy) + "\n")
    receipt = export(source, target, {("ami_train", "ES2006c"): session})
    import hashlib

    assert receipt["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert receipt["rows"] == receipt["sessions"] == 1
    assert receipt["by_source"] == {"ami_train": 1}


@pytest.mark.parametrize("field,value", [("audio_path", []), ("audio_length", float("nan")), ("state", {})])
def test_v2_validation_rejects_bad_rows(legacy, session, field, value):
    row = convert_row(legacy, session)
    row[field] = value
    with pytest.raises(ValueError):
        validate_row(row)


def test_merge_gap_source_override():
    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "one"},
        {"start": 2.0, "end": 3.0, "speaker": "S01", "text": "two"},
    ]
    merged, words = reference_items(segments, source="ami_train", config=RewardConfig())
    assert merged == [(0.0, 3.0, "S01")] and len(words) == 2
    separate, _ = reference_items(segments, source="alimeeting_train", config=RewardConfig())
    assert len(separate) == 2
    override = RewardConfig(ref_merge_gap_s_by_source={"alimeeting_train": 1.0})
    assert reference_items(segments, source="alimeeting_train", config=override)[0] == merged


@pytest.mark.parametrize("second_start", [1.0, 0.8])
def test_v2_zero_gap_merges_touching_and_overlapping_turns(second_start):
    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "one"},
        {"start": second_start, "end": 2.0, "speaker": "S01", "text": "two"},
    ]
    config = RewardConfig(w_der=1.0, w_cpwer=0.0)
    turns, words = reference_items(segments, source="alimeeting_train", config=config)
    assert turns == [(0.0, 2.0, "S01")]
    hypothesis = [Segment(0.0, 0.75, "A", "one"), Segment(1.25, 2.0, "A", "two")]
    result = score_span(turns, words, hypothesis, 0.0, 2.0, config=config, language="English")
    assert result["der"] == pytest.approx(1 / 3)
    assert result["score"] == pytest.approx(2 / 3)
    compatible, _ = reference_items(
        segments, source="alimeeting_train", config=RewardConfig(protocol="legacy"), audio_length=2.0
    )
    assert len(compatible) == 2


def test_configurable_overlap_collar_and_weights():
    reference = [(0.0, 10.0, "A"), (5.0, 10.0, "B")]
    words = [(0.0, 10.0, "A", "hello")]
    hypothesis = [Segment(0.0, 10.0, "x", "hello")]
    old = score_span(reference, words, hypothesis, 0, 10)
    main = score_span(
        reference, words, hypothesis, 0, 10, config=RewardConfig(der_collar=0.0, der_include_overlap=True)
    )
    assert old["der"] == 0 and main["der"] == pytest.approx(1 / 3)
    lexical = score_span(reference, words, hypothesis, 0, 10, config=RewardConfig(w_der=0.0, w_cpwer=1.0))
    assert lexical["score"] == 1


def test_language_selects_cpcer_and_cpwer():
    assert language_tokens("你好 OK", "Chinese") == ["你", "好", "o", "k"]
    assert language_tokens("Hello OK", "English") == ["hello", "ok"]
    assert language_tokens("日本語 OK", "Japanese") == list("日本語ok")
    assert language_tokens("한국어 12", "Korean") == list("한국어12")
    assert language_tokens("ภาษาไทย", "Thai") == list("ภาษาไทย")
    with pytest.raises(ValueError, match="language"):
        language_tokens("bonjour", "French")


def test_context_merge_chain_and_limit(legacy, session):
    session["words"] = [
        [269.6, 270.2, "A", "um"],
        [271.14, 272.02, "A", "next"],
        [273.5, 274.0, "A", "further"],
        [277.0, 278.0, "A", "unrelated"],
    ]
    row = convert_row(legacy, session)
    assert [item["text"] for item in row["segments"]] == ["um", "next", "further"]
    assert "next" not in row["text"] and "further" not in row["text"]
    turns, _ = reference_items(row["segments"], source="ami_train", config=RewardConfig())
    assert turns[0][1] == pytest.approx(182.02)
    with pytest.raises(ValueError, match="context limit"):
        RewardConfig(ref_merge_gap_s=2.01)


@pytest.mark.parametrize("kwargs", [{"der_collar": 2.01}, {"ref_merge_gap_s_by_source": {"ami_train": 2.01}}])
def test_reward_config_rejects_context_overflow(kwargs):
    with pytest.raises(ValueError, match="context limit"):
        RewardConfig(**kwargs)
    assert RewardConfig(der_collar=2.0, ref_merge_gap_s=2.0).der_collar == 2.0


@pytest.mark.parametrize("at_start", [True, False])
def test_export_preserves_two_second_collar_context(legacy, session, at_start):
    legacy["windows"] = [[10.0, 10.0]]
    context_start, context_end = (8.0, 8.5) if at_start else (21.5, 22.0)
    session["words"] = [[0.0, 30.0, "A", "hello"], [context_start, context_end, "B", "outside"]]
    row = convert_row(legacy, session)
    assert len(row["segments"]) == 2 and "outside" not in row["text"]
    hypothesis = [Segment(0.5 if at_start else 0.0, 10.0 if at_start else 9.5, "A", "hello")]
    config = RewardConfig(der_collar=2.0)
    production = score_trajectory(row, [WindowOutput(0, 0.0, 10.0, hypothesis)], config=config)
    full_turns = [(start - 10.0, end - 10.0, speaker) for start, end, speaker, _ in session["words"]]
    full_words = [(start - 10.0, end - 10.0, speaker, text) for start, end, speaker, text in session["words"]]
    complete = score_span(full_turns, full_words, hypothesis, 0.0, 10.0, config=config, language="English")
    assert production["win_der"] == complete["der"] == 0.0


def test_reward_config_logged_at_default_warning_level(caplog, legacy, session, monkeypatch):
    module_name = "vibevoice_asr.moss.rl_agent"
    source = Path(__file__).parents[1] / "src/vibevoice_asr/moss/rl_agent.py"
    tree = ast.parse(source.read_text())
    agent_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MossTrajectoryAgentLoop"
    )
    methods = [
        node
        for node in agent_class.body
        if isinstance(node, ast.FunctionDef) and node.name in ("score", "_log_effective")
    ]
    namespace = {
        "__name__": module_name,
        "json": json,
        "logging": logging,
        "RewardConfig": RewardConfig,
        "score_trajectory": score_trajectory,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    from omegaconf import OmegaConf

    config = OmegaConf.create({"reward_mode": "win", "reward": {}})
    agent = type(
        "Agent",
        (),
        {"score": namespace["score"], "_log_effective": namespace["_log_effective"], "_moss": lambda _: config},
    )()
    row = convert_row(legacy, session)
    windows = [WindowOutput(0, 0.0, 90.0, [])]
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(logging.getLogger(module_name), "level", logging.NOTSET)
    assert logging.getLogger(module_name).getEffectiveLevel() == logging.WARNING
    agent.score(row, windows, None)
    agent.score(row, windows, None)
    records = [record for record in caplog.records if record.name == module_name]
    assert len(records) == 1 and records[0].levelno == logging.WARNING
    payload = json.loads(records[0].getMessage().split(": ", 1)[1])
    assert payload["source"] == "ami_train" and payload["language"] == "English"
    assert payload["ref_merge_gap_s"] == 1.0 and payload["protocol"] == "v2"
    assert payload["r_linked"] == "unavailable"


def test_legacy_reconstructs_absolute_quantization_and_strict_gap():
    segments = [
        {"start": 0.0004, "end": 1.0004, "speaker": "S01", "text": "OK"},
        {"start": 2.0004, "end": 3.0004, "speaker": "S01", "text": "好"},
    ]
    config = RewardConfig(protocol="legacy")
    turns, words = reference_items(segments, source="ami_train", config=config, offset=90.0, audio_length=90.0)
    assert turns == [(90.0, 91.0, "S01"), (92.0, 93.0, "S01")]
    result = score_span(turns, words, [Segment(90, 91, "A", "O K")], 90, 180, config=config, language="Chinese")
    assert result["cp_len"] == 2
    assert result["cp_err"] == 2


@pytest.mark.parametrize("kwargs", [{"der_collar": -1}, {"w_der": float("nan")}, {"der_include_overlap": "false"}])
def test_invalid_reward_config(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)


def test_text_is_not_reference_and_invalid_reward_is_zero(legacy, session):
    row = convert_row(legacy, session)
    original = copy.deepcopy(row["segments"])
    row["text"] = "intentionally incorrect"
    turns, words = reference_items(row["segments"], source=row["source"], config=RewardConfig())
    window = WindowOutput(0, 0.0, 90.0, [Segment(0.4, 1.0, "S01", "hello")], False)
    result = trajectory_reward([window], turns, words, mode="win", language=row["language"])
    assert result["score"] == 0 and "r_linked" not in result
    assert row["segments"] == original


@pytest.mark.parametrize("protocol", ["v2", "legacy"])
def test_production_trajectory_scoring_uses_segments_only(legacy, session, protocol):
    row = convert_row(legacy, session)
    row["text"] = "ignored"
    windows = [WindowOutput(0, 0.0, 90.0, [Segment(0.4, 1.0, "S01", "hello")]), WindowOutput(1, 90.0, 180.0, [], False)]
    result = score_trajectory(row, windows, config=RewardConfig(protocol=protocol))
    assert result["n_windows"] == 2 and result["invalid"] == 1 and result["score"] == 0
    assert "r_linked" not in result


@pytest.mark.parametrize("enable_prefix", [False, True])
def test_trajectory_memory_starts_empty_and_prefix_can_be_disabled(enable_prefix):
    sample_rate = 16000
    memory = SessionMemory(
        np.ones(20 * sample_rate, dtype=np.float32),
        sample_rate,
        [(0.0, 10.0), (10.0, 10.0)],
        use_memory=enable_prefix,
        config=replace(MemoryConfig.m3b(), campplus_fallback=False),
    )
    assert memory.bank is None
    assert len(memory.next_input()) == 10 * sample_rate
    first = memory.consume("[0.00][S01]hello[5.00]")
    assert first["prefix_len"] == 0
    second_audio = memory.next_input()
    second = memory.consume("[0.00][S01]hello again[5.00]")
    assert (second["prefix_len"] > 0) is enable_prefix
    assert (len(second_audio) > 10 * sample_rate) is enable_prefix


def test_shared_asr_audio_list_and_percentage_loader(tmp_path):
    import soundfile as sf

    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.utils.audio import load_audio

    sample_rate = 16000
    waveform = np.linspace(-0.5, 0.5, 4 * sample_rate, dtype=np.float32)
    path = tmp_path / "audio.wav"
    sf.write(path, waveform, sample_rate, subtype="FLOAT")
    paths = [f"{path}#25%:50%", f"{path}#50%:75%"]
    dataset = ASRDataset.__new__(ASRDataset)
    dataset.ds = [{"audio_path": paths, "prompt": [], "extra_info": {}}]
    dataset.groups, dataset.prompt_key = None, "prompt"
    row = dataset[0]
    assert [segment["audio_path"] for segment in row["asr_segments"]] == paths
    for index, segment in enumerate(row["asr_segments"], start=1):
        audio, rate = load_audio(segment)
        assert rate == sample_rate
        np.testing.assert_array_equal(audio, waveform[index * sample_rate : (index + 1) * sample_rate])
