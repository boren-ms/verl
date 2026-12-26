"""官方DOVER-Lap融合；全文固定offset0，只按时间重叠改speaker。"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from vibevoice_asr.meeting_eval import hypothesis_rttm_lines


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        elif end > start:
            result.append((start, end))
    return result


def overlap(left, right):
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in left for c, d in right)


def read_turns(path):
    result = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        start, length = float(fields[3]), float(fields[4])
        if fields[0] != "SPEAKER" or not math.isfinite(start + length) or length <= 0:
            raise ValueError(f"Invalid RTTM turn: {line}")
        result[fields[1]][fields[7]].append((start, start + length))
    return {
        session: {speaker: merged(turns) for speaker, turns in speakers.items()} for session, speakers in result.items()
    }


def relabel(details, fused):
    output, audit = [], {}
    for row in details:
        segments = json.loads(row["raw_response"])
        original = defaultdict(list)
        for segment in segments:
            original[str(segment["Speaker"])].append((float(segment["Start"]), float(segment["End"])))
        original = {speaker: merged(turns) for speaker, turns in original.items()}
        target = fused.get(row["id"], {})
        source_labels, labels = sorted(original), sorted(target)
        mapping = {speaker: f"original:{speaker}" for speaker in source_labels}
        if source_labels and labels:
            scores = np.array([[overlap(original[a], target[b]) for b in labels] for a in source_labels])
            indices, assigned = linear_sum_assignment(-scores)
            mapping.update({source_labels[i]: labels[j] for i, j in zip(indices, assigned, strict=True)})
        changed, tied = 0, 0
        new_segments = []
        for segment in segments:
            speaker = mapping[str(segment["Speaker"])]
            duration = [(float(segment["Start"]), float(segment["End"]))]
            amounts = {label: overlap(duration, turns) for label, turns in target.items()}
            maximum = max(amounts.values(), default=0.0)
            winners = [label for label, value in amounts.items() if math.isclose(value, maximum, abs_tol=1e-8)]
            if maximum > 0 and len(winners) == 1:
                changed += winners[0] != speaker
                speaker = winners[0]
            else:
                tied += 1
            new_segments.append({**segment, "Speaker": speaker})
        if [{k: v for k, v in segment.items() if k != "Speaker"} for segment in new_segments] != [
            {k: v for k, v in segment.items() if k != "Speaker"} for segment in segments
        ]:
            raise ValueError("Text or timestamps changed during speaker relabeling")
        output.append({**row, "raw_response": json.dumps(new_segments, ensure_ascii=False)})
        audit[row["id"]] = {
            "global_mapping": mapping,
            "locally_reassigned": changed,
            "ties_or_no_overlap_kept_global_mapping": tied,
            "segments": len(segments),
        }
    return output, audit


def main(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) != 19:
        raise ValueError("Fusion requires hidden GPU and nice19")
    if len(args.inputs) not in (2, 3):
        raise ValueError("E2 requires three offsets; E3(b) requires two systems")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = []
    for index, path in enumerate(args.inputs):
        destination = args.output / f"input-{index}.rttm"
        if path.suffix == ".rttm":
            if index == 0:
                raise ValueError("The first system must provide offset0 text details")
            destination.write_bytes(path.read_bytes())
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            destination.write_text("".join(hypothesis_rttm_lines(rows)))
        inputs.append(destination)
    fused = args.output / "fused.rttm"
    command = [
        os.environ.get("DOVER_LAP_PYTHON", sys.executable),
        "-c",
        "from dover_lap.dover_lap import main; main()",
        str(fused),
        *map(str, inputs),
        "--uem-file",
        str(args.uem),
        "--random-seed",
        "0",
        "--gaussian-filter-std",
        "0.5",
        "--label-mapping",
        "greedy",
        "--weight-type",
        "rank",
        "--dover-weight",
        "0.1",
    ]
    subprocess.run(command, check=True)
    if not fused.is_file():
        raise RuntimeError("Official DOVER-Lap CLI did not write the output RTTM")
    details = [json.loads(line) for line in args.inputs[0].read_text().splitlines() if line.strip()]
    output, audit = relabel(details, read_turns(fused))
    (args.output / "details.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))
    (args.output / "fusion.json").write_text(
        json.dumps(
            {
                "package": "official dover-lap 1.3.2",
                "commit": "0166e2df83bc1cc32cd81fa278cc728276ca396a",
                "command": command,
                "text_source": str(args.inputs[0]),
                "text_and_times_unchanged": True,
                "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.inputs},
                "audit": audit,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--uem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
