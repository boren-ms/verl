"""按会话配对bootstrap，双解码在会话内平均计数；不估训练seed方差。"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

TERMS = ("scored_speaker_time", "missed_speaker_time", "falarm_speaker_time", "speaker_error_time")


def load_runs(root, runs, dataset):
    values = [json.loads((root / run / f"{dataset}.json").read_text()) for run in runs.split(",")]
    sessions = sorted(values[0]["sessions"])
    if any(sorted(value["sessions"]) != sessions for value in values):
        raise ValueError("Repeat session coverage differs")
    counts = []
    for session in sessions:
        rows = []
        for value in values:
            der = value["per_session"]["der"]["collar0_all"][session]
            text = value["per_session"]["text"][session]
            rows.append([*[der[key] for key in TERMS], text["length"], text["cp_errors"]])
        counts.append(np.mean(rows, axis=0))
    return sessions, np.asarray(counts)


def rates(counts):
    total = counts.sum(axis=-2)
    return np.stack(
        (
            100 * total[..., 1:4].sum(axis=-1) / total[..., 0],
            100 * total[..., 1] / total[..., 0],
            100 * total[..., 2] / total[..., 0],
            100 * total[..., 3] / total[..., 0],
            100 * total[..., 5] / total[..., 4],
        ),
        axis=-1,
    )


def compare(reference, candidate, samples=2000):
    if reference.shape != candidate.shape:
        raise ValueError("Paired session dimensions differ")
    indices = np.random.default_rng(20261222).integers(0, len(reference), (samples, len(reference)))
    old, new = rates(reference), rates(candidate)
    old_boot, new_boot = rates(reference[indices]), rates(candidate[indices])
    result = {}
    for index, key in enumerate(("DER", "miss", "FA", "conf", "cp_text")):

        def interval(values):
            return np.quantile(values, [0.025, 0.975]).tolist()

        gain = None if old[index] == 0 else float(1 - new[index] / old[index])
        gain_ci = None if np.any(old_boot[:, index] == 0) else interval(1 - new_boot[:, index] / old_boot[:, index])
        result[key] = {
            "A_percent": float(old[index]),
            "B_percent": float(new[index]),
            "A_95CI_percent": interval(old_boot[:, index]),
            "B_95CI_percent": interval(new_boot[:, index]),
            "gain_1_minus_B_over_A": gain,
            "gain_95CI": gain_ci,
            "delta_pp": float(new[index] - old[index]),
            "delta_95CI_pp": interval(new_boot[:, index] - old_boot[:, index]),
        }
    return result


def main(args):
    if os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Comparison requires nice19 and hidden GPU")
    output = {
        "reference": args.reference,
        "candidate": args.candidate,
        "bootstrap_samples": 2000,
        "unit": "session",
        "repeats": "mean counts within session",
        "training_seeds": 1,
        "limitation": "单seed，不包含训练seed方差，不声称具有检测功效；s25只作保护线。",
        "datasets": {},
    }
    for dataset in ("ami-dev", "alimeeting-eval"):
        sessions, reference = load_runs(args.root, args.reference, dataset)
        other_sessions, candidate = load_runs(args.root, args.candidate, dataset)
        if sessions != other_sessions:
            raise ValueError("Reference and candidate session coverage differs")
        output["datasets"][dataset] = {"sessions": sessions, "metrics": compare(reference, candidate)}
    if args.step == 25:
        metrics = [row["metrics"] for row in output["datasets"].values()]
        stop = all(row["DER"]["delta_pp"] > 0.4 for row in metrics) or any(
            row["cp_text"]["gain_1_minus_B_over_A"] < -0.02 for row in metrics
        )
        output.update(step=25, stop=bool(stop), rule="两集DER均恶化>0.4pp，或任一文本相对恶化>2%即停")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int)
    main(parser.parse_args())
