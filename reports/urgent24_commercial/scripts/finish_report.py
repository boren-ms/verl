import argparse
import json
import subprocess
import sys
from pathlib import Path

import blobfile as bf

from recipe.phimm.tools.urgent24_simulate import read_meta
from recipe.phimm.tools.urgent24_wer_report import aggregate, load_results

parser = argparse.ArgumentParser()
parser.add_argument("--scheme", choices=["A", "B"], default="A")
args = parser.parse_args()
root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim"
freeze_name = "freeze.json" if args.scheme == "A" else "freeze_ghost.json"
frozen_path = root / freeze_name
bf.copy(prefix + "/commercial/" + freeze_name, str(frozen_path), overwrite=True)
frozen = json.loads(frozen_path.read_text())
if not frozen["frozen"]:
    raise ValueError("配置未冻结。")
results = root / "results"
results.mkdir(exist_ok=True)
baselines, references, variants = [], [], []
for index in [1, 2, 3]:
    target = results / ("A" + str(index) + ".jsonl")
    bf.copy(prefix + "/results/" + target.name, str(target), overwrite=True)
    baselines.append(str(target))
for seed in [0, 1, 2]:
    target = results / ("tut_fixed_alloriginal_fft_seed" + str(seed) + ".jsonl")
    bf.copy(prefix + "/results/" + target.name, str(target), overwrite=True)
    references.append(str(target))
reference_meta = read_meta(Path("/tmp/urgent24_offset_task/meta.tsv"))
for path, expected_percent in zip(references, [9.19385, 9.10218, 9.01591], strict=True):
    measured = aggregate(load_results(path, reference_meta, "urgent2024"), reference_meta)["overall"]["wer"]
    if abs(100 * measured - expected_percent) > 0.00001:
        raise ValueError("item141最终补齐WHAM的参考身份不符：" + path)
variant_names = (
    [frozen["selected"]["name"], "seed1", "seed2"]
    if args.scheme == "A"
    else [frozen["selected"]["name"], "ghost_seed1", "ghost_seed2"]
)
for name in variant_names:
    target = results / (name + "_full.jsonl")
    bf.copy(prefix + "/commercial/results/" + target.name, str(target), overwrite=True)
    variants.append(str(target))
output = root / ("acceptance" if args.scheme == "A" else "acceptance_ghost")
subprocess.run(
    [
        sys.executable,
        "-m",
        "recipe.phimm.tools.urgent24_commercial_report",
        "--meta",
        "/tmp/urgent24_offset_task/meta.tsv",
        "--holdout",
        str(root / "holdout.json"),
        "--baseline",
        *baselines,
        "--variants",
        *variants,
        "--references",
        *references,
        "--freeze",
        str(frozen_path),
        "--output",
        str(output),
    ],
    check=True,
)
for suffix in [".json", ".md"]:
    bf.copy(str(output.with_suffix(suffix)), prefix + "/commercial/" + output.name + suffix, overwrite=True)
report = json.loads(output.with_suffix(".json").read_text())
for partition, summary in report["partitions"].items():
    overall = next(row for row in summary["groups"] if row["group"] == "overall")
    print(
        json.dumps(
            {"partition": partition, "overall": overall, "all_seeds_pass": summary["all_seeds_pass"]},
            ensure_ascii=False,
        ),
        flush=True,
    )
