"""Remote CPU-only export of single-window v2 rows (one 90 s window per row) and a receipt.

Every window of the frozen P3v3 trajectories becomes one row through the same
``convert_row`` rule as the trajectory export (``rl_data.window_rows``). The script
checks the frozen legacy input (SHA256 prefix 12fe2ddf, 4116 rows) and, when ``--v2``
is given, that each window's selector equals the matching entry of the v2 trajectory
row and that the v2 file is the reviewed one (SHA256 prefix 13ab53c7).
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from export import load_sessions
from vibevoice_asr.moss.rl_data import open_text, window_rows

LEGACY_SHA_PREFIX = "12fe2ddf"
V2_SHA_PREFIX = "13ab53c7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--v2", help="v2 trajectory JSONL to cross-check window selectors against")
    args = parser.parse_args()
    root = args.root.rstrip("/")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(root)
    v2_rows, v2_digest = {}, hashlib.sha256()
    if args.v2:
        with open_text(args.v2) as stream:
            for line in stream:
                v2_digest.update(line.encode("utf-8"))
                if line.strip():
                    row = json.loads(line)
                    v2_rows[row["id"]] = row["audio_path"]
        if not v2_digest.hexdigest().startswith(V2_SHA_PREFIX) or len(v2_rows) != 4116:
            raise ValueError("v2 trajectory file is not the reviewed export")
    digest, input_digest = hashlib.sha256(), hashlib.sha256()
    by_source, sessions_seen, selectors, checked, rows = Counter(), set(), Counter(), 0, 0
    target_path = output / "p3v3_train.win1.v2.jsonl"
    with open_text(root + "/traj/p3v3_train.jsonl") as source, open_text(target_path, "w") as target:
        for line in source:
            input_digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            old = json.loads(line)
            key = (old["data_source"], old["session"])
            singles = window_rows(old, sessions[key])
            if v2_rows:
                expected = v2_rows[old["traj_id"]]
                if [row["audio_path"] for row in singles] != expected:
                    raise ValueError(f"Window selectors differ from the v2 trajectory {old['traj_id']}")
                checked += len(singles)
            for row in singles:
                payload = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                target.write(payload)
                digest.update(payload.encode("utf-8"))
                by_source[row["source"]] += 1
                selectors[row["audio_path"]] += 1
                rows += 1
            sessions_seen.add(key)
    if not input_digest.hexdigest().startswith(LEGACY_SHA_PREFIX):
        raise ValueError("Frozen legacy input verification failed")
    receipt = {
        "input_sha256": input_digest.hexdigest(),
        "v2_trajectory_sha256": v2_digest.hexdigest() if args.v2 else None,
        "v2_selectors_checked": checked,
        "sha256": digest.hexdigest(),
        "rows": rows,
        "unique_windows": len(selectors),
        "repeated_windows": sum(count - 1 for count in selectors.values() if count > 1),
        "sessions": len(sessions_seen),
        "by_source": dict(by_source),
        "output": str(target_path),
    }
    (output / "export-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
