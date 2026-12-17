"""从本轮和官方已有归档收集报告元数据，不搬运整卷音频。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf

ROOT = Path("/tmp/ls_urgent_sim/step1")
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"
UPSTREAM = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim"


def copy(pair):
    source, destination = pair
    destination.parent.mkdir(exist_ok=True, parents=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    bf.copy(source, str(temporary), overwrite=True)
    temporary.replace(destination)


def main(results=False):
    tasks = []
    for split in ("test-clean", "test-other", "dev-clean", "dev-other"):
        for seed in (0, 1):
            name = split + "_seed" + str(seed)
            for filename in ("plan.json", "audit.json", "diagnostics.json", "data_zip.jsonl"):
                relative = "renders/" + name + "/" + filename
                tasks.append((PREFIX + "/" + relative, ROOT / relative))
    for filename in ("signals.md", "signal_statistics.json"):
        tasks.append((PREFIX + "/" + filename, ROOT / filename))
    tasks.append((UPSTREAM + "/commercial/r2/official_meta.tsv", ROOT / "official_meta.tsv"))
    for number in (1, 2, 3):
        relative = "results/A" + str(number) + ".jsonl"
        tasks.append((UPSTREAM + "/" + relative, ROOT / "official" / ("A" + str(number) + ".jsonl")))
    if results:
        for filename in ("results.jsonl", "timing.json", "effective_eval.yaml"):
            tasks.append((PREFIX + "/" + filename, ROOT / filename))
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(copy, tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    main(args.results)
