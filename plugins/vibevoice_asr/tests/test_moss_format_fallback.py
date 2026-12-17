"""Synthetic format retry tests; no model, audio files, or GPU required."""

import copy

import numpy as np
import pytest
from vibevoice_asr.moss.convert import convert_row
from vibevoice_asr.moss.format import parse_moss
from vibevoice_asr.moss.format_fallback import local_windows, quality, retry_row
from vibevoice_asr.moss.memory import MemoryConfig, SessionMemory
from vibevoice_asr.moss.session_merge import m2_cluster, m2_windows


@pytest.mark.parametrize("raw", ["正文没有标记", "[0:00][S01]bad[0:02]", "[0][S01]unfinished", "[0][S01][noise][1]"])
def test_nonempty_unparseable_is_unqualified(raw):
    assert quality(raw)["unqualified"]


@pytest.mark.parametrize("raw", ["", " \n\t", "[0][S01]好[1]", "[.0][S123]nested [event] text[2.00]"])
def test_qualified(raw):
    assert not quality(raw)["unqualified"]
    assert quality(raw)["valid_segments"] == len(parse_moss(raw))


def test_exact_half_boundary_and_whitespace():
    valid = "[0][S01]x[1]"
    assert quality("x" * len(valid) + " " * 100 + valid)["unqualified"]
    assert not quality("x" * (len(valid) - 1) + valid)["unqualified"]
    assert quality("garbage" + valid)["discarded_characters"] == 7


@pytest.mark.parametrize(
    "raw",
    [
        "bad[[0][S01]x[1]",
        "[bad][0][S01]x[1]",
        "[0][oops[0][S01]x[1]",
        "[0][S01]a[1]continuation[2][3][S02]b[4]tail",
        "[0][S01]a[1]\n[2][S02]b[3]incomplete",
    ],
)
def test_span_parser_matches_upstream(raw):
    assert quality(raw)["valid_segments"] == len(parse_moss(raw))
    assert 0 <= quality(raw)["discarded_characters"] <= quality(raw)["total_characters"]


def fixture_row(raws, *, length=180):
    wav = np.arange(length * 10, dtype=np.float32)
    config = MemoryConfig.m3b()
    session = SessionMemory(
        wav,
        10,
        [(offset, min(90, length - offset)) for offset in range(0, length, 90)],
        config=config,
        embed=lambda audio: np.array([1.0, 0.0]),
    )
    for raw in raws:
        session.next_input()
        session.consume(raw, generated_tokens=10, truncated=False)
    return (
        {
            "id": "synthetic",
            "mode": "m3b",
            "windows": session.windows,
            "window_seconds": 90,
            "generate_s": 1,
            "duration": length,
        },
        wav,
        config,
    )


def test_retry_preserves_good_parent_and_exact_prefix():
    row, wav, config = fixture_row(["[0][S01]valid prefix[6]", "malformed"])
    original = copy.deepcopy(row)
    inputs = []

    def generate(prompt, audios, sr):
        assert prompt == "same prompt" and sr == 10
        inputs.extend(audios)
        return [{"raw": "[8][S01]child[10]", "generated_tokens": 9} for audio in audios]

    result = retry_row(row, wav, 10, generate, prompt_text="same prompt", config=config, max_new_tokens=99)
    assert row == original
    assert result["windows"][0] is row["windows"][0]
    assert len(inputs) == 3
    assert all(len(audio) == 380 for audio in inputs)
    for index, audio in enumerate(inputs):
        np.testing.assert_array_equal(audio[:80], inputs[0][:80])
        np.testing.assert_array_equal(audio[80:], wav[900 + index * 300 : 1200 + index * 300])
    effective = list(local_windows(result["windows"]))
    assert [window["offset"] for window, segments in effective] == [0, 90, 120, 150]
    assert [segments[0].start for window, segments in effective] == [0, 90, 120, 150]
    units = m2_windows(result["windows"])
    labels = [segments[0].speaker for index, lo, hi, segments in units]
    assert len(set(labels)) == 4
    converted = convert_row(result, {label: "spk00" for label in labels})
    assert converted["n_windows"] == 4
    assert converted["generated_tokens"] == 47
    with pytest.raises(ValueError, match="requires a local-unit"):
        convert_row(result)


def test_partial_last_window_and_still_bad_children():
    row, wav, config = fixture_row(["malformed"], length=65)
    calls = []

    def generate(prompt, audios, sr):
        calls.append([len(audio) / sr for audio in audios])
        return [{"raw": "x" * 100 + "[0][S01]ok[1]", "generated_tokens": 50} for audio in audios]

    result = retry_row(row, wav, 10, generate, prompt_text="p", config=config, max_new_tokens=50)
    assert calls == [[30, 30, 5]]
    children = result["windows"][0]["format_fallback"]
    assert all(child["format_quality"]["unqualified"] and child["truncated"] for child in children)
    assert all(len(segments) == 1 for child, segments in local_windows(result["windows"]))
    with pytest.raises(ValueError, match="already contains"):
        retry_row(result, wav, 10, generate, prompt_text="p", config=config, max_new_tokens=50)


def test_no_retry_means_identical_conversion():
    row, wav, config = fixture_row(["[0][S01]valid[1]"], length=90)

    def generate(*args):
        pytest.fail("qualified window must never be decoded")

    result = retry_row(row, wav, 10, generate, prompt_text="p", config=config, max_new_tokens=99)
    assert result["windows"] == row["windows"]
    assert convert_row(result, {"w000_S01": "spk00"}) == convert_row(row, {"w000_S01": "spk00"})


def test_same_child_cannot_merge_but_different_children_can():
    embeddings = [np.array([1.0, 0.0])] * 3
    mapping = m2_cluster(["w001_S01", "w001_S02", "w002_S01"], [1, 1, 2], embeddings, 0.4)
    assert mapping["w001_S01"] != mapping["w001_S02"]
    assert mapping["w002_S01"] in {mapping["w001_S01"], mapping["w001_S02"]}
