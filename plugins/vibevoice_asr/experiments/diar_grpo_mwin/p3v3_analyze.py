"""P3v3 evaluation tables: per-run metrics, two-run means, noise band, and checks against PX.

usage (scoring venv with meeteval, for DavidAI):
  python p3v3_analyze.py OUT_DIR SPEC.json
SPEC.json: {"systems": {"<group>": {"r1": [score_dir, run_id] | {"<dataset>"|"*": [score_dir, run_id]}, "r2": ...}, ...},
            "datasets": [...], "baseline_groups": ["PX", "M2-vLLM"], "px": "PX", "candidates": ["..."]}
Metrics use the same definitions as P3-E0d (e0d_analyze.load_system): DER c0.25 excluding overlap,
miss/FA/confusion, cpWER, speaker-count error; DavidAI raw (no P1).
Noise band per dataset and metric = max over baseline groups of |r1 - r2| (P3-E0d definition).
A candidate improves on PX when mean(PX) - mean(candidate) > noise band (lower is better for every metric
used; speaker-count error uses the absolute error).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e0d_analyze import METRICS, load_system  # noqa: E402

NAMES = {
    "davidai-test": "DavidAI",
    "aishell4-test": "AISHELL-4",
    "alimeeting-test": "AliMeeting Test",
    "ami-ihm": "AMI-IHM",
    "ami-sdm": "AMI-SDM",
    "ami-dev": "AMI dev",
}
SHOW = ["DER", "DER_miss", "DER_fa", "DER_conf", "cpWER", "spk_signed_err", "spk_abs_err"]


def main(out_dir, spec_path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(spec_path).read_text())
    rows, runs = [], {}
    for group, reps in spec["systems"].items():
        for rep, src in reps.items():
            for ds in spec["datasets"]:
                # src: [score_dir, run_id] for every dataset, or {dataset or "*": [score_dir, run_id]}
                pick = src if isinstance(src, list) else src.get(ds, src.get("*"))
                if pick is None:
                    continue
                score_dir, run_id = pick
                try:
                    m, _ = load_system(score_dir, ds)
                except FileNotFoundError:
                    continue
                runs[(group, rep, ds)] = m
                rows.append({"group": group, "rep": rep, "dataset": ds, "score_dir": score_dir, "run_id": run_id, **m})
    mean, band = {}, {}
    for group, reps in spec["systems"].items():
        for ds in spec["datasets"]:
            vals = [runs[(group, r, ds)] for r in reps if (group, r, ds) in runs]
            if len(vals) == len(reps):
                mean[(group, ds)] = {k: sum(v[k] for v in vals) / len(vals) for k in METRICS}
    for ds in spec["datasets"]:
        b = {}
        for k in METRICS:
            d = [
                abs(runs[(g, "r1", ds)][k] - runs[(g, "r2", ds)][k])
                for g in spec["baseline_groups"]
                if (g, "r1", ds) in runs and (g, "r2", ds) in runs
            ]
            if d:
                b[k] = max(d)
        band[ds] = b
    checks = {}
    px = spec["px"]
    for cand in spec.get("candidates", []):
        for ds in spec["datasets"]:
            if (cand, ds) not in mean or (px, ds) not in mean:
                continue
            c = {}
            for k in SHOW:
                kk = "spk_abs_err" if k == "spk_signed_err" else k
                delta = mean[(cand, ds)][kk] - mean[(px, ds)][kk]
                c[kk] = {"delta": delta, "band": band[ds].get(kk), "better": -delta > band[ds].get(kk, float("inf")),
                         "worse": delta > band[ds].get(kk, float("inf"))}
            checks[f"{cand}|{ds}"] = c
    (out / "p3v3_runs.json").write_text(json.dumps(rows, indent=1))
    (out / "p3v3_analysis.json").write_text(
        json.dumps({"mean": {f"{g}|{d}": v for (g, d), v in mean.items()}, "band": band, "checks": checks}, indent=1)
    )
    lines = ["| 数据集 | 系统 | DER | 漏检 | 误检 | 混淆 | cpWER | 说话人数误差（有符号/绝对） | Run ID |", "|---|---|---|---|---|---|---|---|---|"]
    for ds in spec["datasets"]:
        for r in rows:
            if r["dataset"] != ds:
                continue
            lines.append(
                f"| {NAMES.get(ds, ds)} | {r['group']} {r['rep']} | {r['DER']:.2f} | {r['DER_miss']:.2f} | {r['DER_fa']:.2f} | "
                f"{r['DER_conf']:.2f} | {r['cpWER']:.2f} | {r['spk_signed_err']:+.2f} / {r['spk_abs_err']:.2f} | `{r['run_id']}` |"
            )
    lines += ["", "| 数据集 | 系统（两次均值） | DER | 漏检 | 误检 | 混淆 | cpWER | 说话人数绝对误差 |", "|---|---|---|---|---|---|---|---|"]
    for ds in spec["datasets"]:
        for g in spec["systems"]:
            if (g, ds) in mean:
                m = mean[(g, ds)]
                lines.append(
                    f"| {NAMES.get(ds, ds)} | {g} | {m['DER']:.2f} | {m['DER_miss']:.2f} | {m['DER_fa']:.2f} | {m['DER_conf']:.2f} | "
                    f"{m['cpWER']:.2f} | {m['spk_abs_err']:.2f} |"
                )
        if band.get(ds):
            b = band[ds]
            lines.append(
                f"| {NAMES.get(ds, ds)} | 噪声带 | {b.get('DER', float('nan')):.2f} | {b.get('DER_miss', float('nan')):.2f} | "
                f"{b.get('DER_fa', float('nan')):.2f} | {b.get('DER_conf', float('nan')):.2f} | {b.get('cpWER', float('nan')):.2f} | "
                f"{b.get('spk_abs_err', float('nan')):.2f} |"
            )
    (out / "p3v3_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
