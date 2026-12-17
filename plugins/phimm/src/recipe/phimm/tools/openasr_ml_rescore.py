"""Rescore a saved OpenASR validation dump with the current OpenASR-ML scorers.

Reads ``val_data_gen/<step>.jsonl`` rows (``output``, ``gts``, ``asr_data_source``,
``asr_detail``) and rescores the multilingual sources through the shared v2611_dev
reward map, so each source reports the legacy ``p_err`` next to the leaderboard
``lb_p_err``. Other sources keep their saved counts. Prints one JSON object with
fraction-valued pooled rates per source plus the saved-count ``p_err`` for checking.
CORAAL's ``saved_p_err`` is its macro (eight-subset mean, parsed from ``asr_detail``) and
``saved_pooled_p_err`` its corpus-pooled WER; ``openlong`` reports the three-corpus mean.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import blobfile as bf
from omegaconf import OmegaConf

from recipe.phimm.agentic.scoring import aggregate_error_rates, score_response

RESCORED = {"val_openasr_ml_lb", "val_openasr_hi_in"}


@cache
def scoring_config():
    config_dir = Path(__file__).parents[1] / "config"
    return OmegaConf.merge(
        OmegaConf.load(config_dir / "reward/asr.yaml"), OmegaConf.load(config_dir / "v2611_dev/base.yaml")
    )


def rescore_line(line):
    row = json.loads(line)
    source = row["asr_data_source"]
    detail = row.get("asr_detail")
    info = json.loads(detail) if isinstance(detail, str) else detail
    # Keep only extra_info.id, from which CORAAL subsets are parsed for the saved macro.
    identifier = ((info or {}).get("extra_info") or {}).get("id")
    saved = {"n_err": row.get("n_err"), "n_ref": row.get("n_ref"), "asr_detail": {"extra_info": {"id": identifier}}}
    if scoring_config().reward_map.get(source) not in RESCORED:
        return source, saved, None
    # Score the raw segment responses, as ASRAgentLoop.run does during validation.
    response = info.get("segment_outputs") or (row["output"] or "")
    result = score_response(
        scoring_config(),
        {"data_source": source, "reward_model": {"ground_truth": row["gts"]}, "extra_info": info["extra_info"]},
        response,
    )
    return source, saved, {k: result.get(k) for k in ("n_err", "n_ref", "lb_n_err", "lb_n_ref")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", help="Local or az:// path of a val_data_gen <step>.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sources, saved_counts, new_counts = [], {"n_err": [], "n_ref": [], "asr_detail": []}, {}
    keys = ("n_err", "n_ref", "lb_n_err", "lb_n_ref")
    with bf.BlobFile(args.dump, "r") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source, saved, new in pool.map(rescore_line, stream, chunksize=64):
            sources.append(source)
            for key in saved_counts:
                saved_counts[key].append(saved[key])
            for key in keys:
                new_counts.setdefault(key, []).append(None if new is None else new[key])
    saved = aggregate_error_rates(sources, saved_counts)
    new = aggregate_error_rates(sources, new_counts)
    out = {}
    for source in sorted(set(sources)):
        entry = {"rows": sources.count(source), "saved_p_err": saved.get(f"val-core/{source}/p_err/mean@1")}
        if f"val-core/{source}/lb_p_err/mean@1" in new:
            entry["p_err"] = new.get(f"val-core/{source}/p_err/mean@1")
            entry["lb_p_err"] = new[f"val-core/{source}/lb_p_err/mean@1"]
        if f"val-aux/{source}/pooled_p_err/mean@1" in saved:
            entry["saved_pooled_p_err"] = saved[f"val-aux/{source}/pooled_p_err/mean@1"]
        out[source] = entry
    if "val-core/openlong/p_err/mean@1" in saved:
        out["openlong"] = {"saved_p_err": saved["val-core/openlong/p_err/mean@1"]}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
