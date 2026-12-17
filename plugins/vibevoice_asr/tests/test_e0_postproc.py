"""E0 pause-splitting post-processing must change only time boundaries, never the lexical stream."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/diar_grpo/e0_postproc/postproc.py"


def _write_audio(path, sr=16000):
    # voiced [0, 1) and [2, 3), silence in between: the energy VAD splits a 0-3 s segment in two
    rng = np.random.default_rng(0)
    x = np.zeros(3 * sr, dtype=np.float32)
    x[:sr] = 0.3 * rng.standard_normal(sr)
    x[2 * sr :] = 0.3 * rng.standard_normal(sr)
    sf.write(path, x, sr)


def _run(tmp_path, variant, segments):
    _write_audio(tmp_path / "s1.wav")
    row = {"id": "s1", "audio_path": str(tmp_path / "s1.wav"), "raw_response": json.dumps(segments), "truncated": False}
    details = tmp_path / "details.jsonl"
    details.write_text(json.dumps(row) + "\n")
    out = tmp_path / f"{variant}.jsonl"
    env_path = f"{REPO / 'plugins/vibevoice_asr/src'}"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--variant",
            variant,
            "--details",
            str(details),
            "--audio-dir",
            str(tmp_path),
            "--lang",
            "en",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        env={"PYTHONPATH": env_path, "PATH": "/usr/bin:/bin"},
    )
    return row, json.loads(out.read_text())


def _lexical(row):
    import vibevoice_asr.meeting_eval as me

    me.LENIENT = True
    segments, _ = me.hypothesis_seglst([row], lambda text: text.lower().split())
    return [(s["speaker"], s["words"]) for s in sorted(segments, key=lambda s: s["start_time"])]


@pytest.mark.parametrize("variant", ["P1", "P2", "P4"])
def test_event_tag_is_split_in_time_but_stays_one_non_lexical_tag(tmp_path, variant):
    original, processed = _run(
        tmp_path, variant, [{"Start": 0.0, "End": 3.0, "Speaker": 0, "Content": "[unintelligible speech]"}]
    )
    pieces = json.loads(processed["raw_response"])
    assert len(pieces) == 2  # DER boundaries follow the VAD
    assert {p["Content"] for p in pieces} == {"[unintelligible speech]"}
    assert _lexical(processed) == _lexical(original) == []


@pytest.mark.parametrize("variant", ["P1", "P4"])
def test_lexical_segment_split_keeps_the_word_stream(tmp_path, variant):
    original, processed = _run(
        tmp_path, variant, [{"Start": 0.0, "End": 3.0, "Speaker": 0, "Content": "hello there big world"}]
    )
    pieces = json.loads(processed["raw_response"])
    assert len(pieces) == 2
    assert " ".join(p["Content"] for p in pieces).split() == "hello there big world".split()
    assert " ".join(w for _, w in _lexical(processed)) == " ".join(w for _, w in _lexical(original))
