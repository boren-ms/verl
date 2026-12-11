"""Read saved OpenLong outputs and report upstream corpus and subset WER."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from recipe.phimm.agentic.scoring import OPENLONG_SOURCES, aggregate_error_rates
from recipe.phimm.utils.open_asr_normalizer.openlong import measure_openlong_wer


def score_saved_row(line):
    """Score saved plain hypothesis text without rewriting the input record."""
    row = json.loads(line)
    return {**measure_openlong_wer(row["output"] or "", row["gts"]), "asr_detail": row["asr_detail"]}


def rescore(directory, run, workers=8):
    """Return fraction-valued upstream metrics for one complete saved run."""
    sources = []
    extras = {"n_err": [], "n_ref": [], "asr_detail": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source in OPENLONG_SOURCES:
            with (Path(directory) / f"{run}_{source}.jsonl").open() as stream:
                for result in pool.map(score_saved_row, stream, chunksize=1):
                    sources.append(source)
                    for key in extras:
                        extras[key].append(result[key])
    return aggregate_error_rates(sources, extras)


def main():
    """Print percent-valued WER, including explicitly named pooled comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for run in args.runs:
        metrics = rescore(args.directory, run, args.workers)
        print(
            json.dumps(
                {"run": run, "wer_percent": {key: value * 100 for key, value in metrics.items()}}, sort_keys=True
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
