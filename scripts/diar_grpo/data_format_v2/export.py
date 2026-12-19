"""Remote CPU-only export of the frozen P3v3 training data and a provenance receipt."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from vibevoice_asr.moss.rl_data import export, open_text, read_jsonl
from vibevoice_asr.moss.rl_prep import TAG_RE


def load_sessions(root):
    """Session audio, duration, language and fine-grained words of the three training sources."""
    sessions = {}
    for source in ("ami_train", "alimeeting_train", "aishell4_train"):
        directory = root + "/data/" + source.replace("_", "-")
        words = defaultdict(list)
        with open_text(directory + "/reference.seglst.json") as stream:
            annotations = json.load(stream)
        for item in annotations:
            text = " ".join(TAG_RE.sub(" ", item["words"]).split())
            if text:
                words[item["session_id"]].append((item["start_time"], item["end_time"], item["speaker"], text))
        for row in read_jsonl(directory + "/manifest.jsonl"):
            session = row["id"]
            sessions[(source, session)] = {
                "source": source,
                "session": session,
                "audio_path": directory + "/audio/" + Path(row["audio_path"]).name,
                "duration": row["duration"],
                "language": "English" if source == "ami_train" else "Chinese",
                "words": words[session],
            }
    return sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = args.root.rstrip("/")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(root)
    with open_text(output / "sessions.jsonl", "w") as stream:
        for session in sessions.values():
            stream.write(json.dumps(session, ensure_ascii=False) + "\n")
    receipt = export(root + "/traj/p3v3_train.jsonl", output / "p3v3_train.v2.jsonl", sessions)
    if not receipt["input_sha256"].startswith("12fe2ddf") or receipt["rows"] != 4116:
        raise ValueError(f"Frozen input verification failed: {receipt}")
    (output / "export-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
