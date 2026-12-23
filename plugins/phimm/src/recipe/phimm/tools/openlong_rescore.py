# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Read saved OpenLong outputs and report upstream corpus and subset WER."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from omegaconf import OmegaConf

from recipe.phimm.agentic.scoring import aggregate_error_rates, score_response


@cache
def scoring_config():
    """Load the shared v2611_dev scorer registrations and explicit source map."""
    config_dir = Path(__file__).parents[1] / "config"
    return OmegaConf.merge(
        OmegaConf.load(config_dir / "reward/asr.yaml"), OmegaConf.load(config_dir / "v2611_dev/base.yaml")
    )


def score_saved_row(source_line):
    """Score saved plain hypothesis text without rewriting the input record."""
    source, line = source_line
    row = json.loads(line)
    detail = row["asr_detail"]
    info = json.loads(detail) if isinstance(detail, str) else detail
    result = score_response(
        scoring_config(),
        {
            "data_source": source,
            "reward_model": {"ground_truth": row["gts"]},
            "extra_info": (info or {}).get("extra_info", {}),
        },
        row["output"] or "",
    )
    return {**result, "asr_detail": detail}


def rescore(directory, run, workers=8):
    """Return fraction-valued upstream metrics for one complete saved run."""
    sources = []
    extras = {"n_err": [], "n_ref": [], "asr_detail": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source in ("earnings21", "earnings22", "coraal"):
            with (Path(directory) / f"{run}_{source}.jsonl").open() as stream:
                for result in pool.map(score_saved_row, ((source, line) for line in stream), chunksize=1):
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
        earnings = sum(metrics[f"val-core/earnings{year}/p_err/mean@1"] for year in (21, 22))
        means = {"p_err": (earnings + metrics["val-core/coraal/p_err/mean@1"]) / 3 * 100}
        if "val-core/openlong/macro_p_err/mean@1" in metrics:
            means["macro_p_err"] = metrics["val-core/openlong/macro_p_err/mean@1"] * 100
        print(
            json.dumps(
                {
                    "run": run,
                    "wer_percent": {key: value * 100 for key, value in metrics.items()},
                    "three_corpus_mean_percent": means,
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
