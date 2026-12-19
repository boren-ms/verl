"""Remote integration smoke: perfect bilingual-format input through both frozen scorers."""

import json
import subprocess
import sys
from pathlib import Path

from score import silent_counts
from vibevoice_asr import meeting_eval

root = Path("/root/data/preflight/smoke")
root.mkdir(exist_ok=True)
row = {
    "id": "fixture",
    "language": "Chinese",
    "audio_length": 10.0,
    "source": "aishell4_train",
    "session": "fixture",
    "segments": [
        {"start": 0.0, "end": 2.0, "speaker": "S01", "text": "你好"},
        {"start": 1.0, "end": 3.0, "speaker": "S02", "text": "世界"},
    ],
}
(root / "selected.jsonl").write_text(json.dumps(row) + "\n")
raw = "[0.00][S01]你好[2.00][1.00][S02]世界[3.00]"
records = [
    {
        "id": "fixture",
        "temperature": t,
        "candidate": c,
        "raw": raw,
        "finish_reason": "stop",
        "generated_tokens": 30,
        "prompt_tokens": 10,
    }
    for t in (0.0, 1.0, 1.2)
    for c in range(1 if t == 0 else 16)
]
(root / "raw-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
subprocess.run([sys.executable, "/root/data/preflight/score.py", "--out", str(root), "--shard", "0"], check=True)
scored = json.loads((root / "scored-0.json").read_text())
for result in scored:
    assert result["text"]["cp_errors"] == 0
    assert result["der"]["scored_speaker_time"] == 4.0
    assert sum(result["der"][key] for key in ("missed_speaker_time", "falarm_speaker_time", "speaker_error_time")) == 0
    assert abs(result["score"] - (0 if result["temperature"] == 0 else 0.05 / 6)) < 1e-10
print("INTEGRATION_SMOKE_OK 33 outputs, overlap scored, cpCER=0, DER=0, exact wvote", flush=True)

norm = meeting_eval.QwenNormalizer("/root/data/wvote/score/bundle/pinniped-bundle/vvrepro/qwen2_audio_eval", "zh", True)
detail = {
    "id": "empty",
    "raw_response": json.dumps(
        [
            {"Start": 0, "End": 2, "Speaker": "S01", "Content": "你好"},
            {"Start": 1, "End": 3, "Speaker": "S01", "Content": "啊"},
            {"Start": 1, "End": 2, "Speaker": "S02", "Content": "好"},
        ]
    ),
}
der, text = silent_counts(detail, norm, 10.0, meeting_eval)
assert der["scored_speaker_time"] == 0 and der["falarm_speaker_time"] == 4.0
assert text["length"] == 0 and text["cp_errors"] == 4
print("EMPTY_REFERENCE_DIAGNOSTIC_OK same-speaker union, overlap, FA=4 s, insertions=4", flush=True)
