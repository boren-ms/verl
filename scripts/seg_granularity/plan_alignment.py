import argparse
import json
import sys
from pathlib import Path

from run import dais_groups, david_groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / "runtime/src"), str(root / "runtime/plugins/vibevoice_asr/src")]
    groups = [*dais_groups(root), *david_groups(root)]
    rows = []
    for group in groups:
        segments = [segment for session in group["sessions"] for segment in session["hypothesis"]]
        rows.append(
            dict(
                dataset=group["dataset"],
                model=group["model"],
                repeat=group["repeat"],
                language=group["language"],
                sessions=len(group["sessions"]),
                segments=len(segments),
                audio_s=sum(segment["end"] - segment["start"] for segment in segments),
            )
        )
    (root / "alignment-workload.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                groups=len(rows),
                segments=sum(row["segments"] for row in rows),
                audio_h=sum(row["audio_s"] for row in rows) / 3600,
                en_extra_h=sum(row["audio_s"] for row in rows if row["language"] == "en") / 3600,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
