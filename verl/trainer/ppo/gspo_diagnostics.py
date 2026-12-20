"""Opt-in per-microbatch GSPO diagnostics without changing the policy objective."""

import json
import os
import time
from pathlib import Path

import torch


def dump_gspo_diagnostics(log_ratio, advantages, response_mask, clip_low, clip_high, rollout_is_weights=None):
    """Append detached sequence ratios and kept-token statistics when explicitly enabled."""
    directory = os.environ.get("VERL_GSPO_DIAGNOSTICS_DIR")
    if not directory:
        return
    mask = response_mask.detach().bool().cpu()
    lengths = mask.sum(-1)
    present = lengths > 0
    if not present.any():
        return
    ratios = log_ratio.detach().clamp(max=10.0).exp().cpu()
    adv = advantages.detach().cpu()
    weights = None if rollout_is_weights is None else rollout_is_weights.detach().cpu()
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else int(os.environ.get("RANK", 0))
    rows = []
    for index in torch.where(present)[0].tolist():
        kept_adv = adv[index][mask[index]]
        ratio = ratios[index].item()
        clipped = ((ratio > 1 + clip_high) & (kept_adv > 0)) | ((ratio < 1 - clip_low) & (kept_adv < 0))
        row = {
            "tokens": int(lengths[index]),
            "ratio": ratio,
            "outside_window": ratio < 1 - clip_low or ratio > 1 + clip_high,
            "objective_clipped_token_fraction": float(clipped.float().mean()),
            "advantage_mean": float(kept_adv.mean()),
            "advantage_abs_mean": float(kept_adv.abs().mean()),
        }
        if weights is not None:
            kept_weights = weights[index][mask[index]].float()
            row["tis"] = {
                "count": kept_weights.numel(),
                "sum": float(kept_weights.sum()),
                "min": float(kept_weights.min()),
                "max": float(kept_weights.max()),
                "zero_count": int((kept_weights == 0).sum()),
                "histogram_edges": [0, 0.1, 0.5, 0.9, 1, 1.1, 2, 5, 10],
                "histogram_counts": torch.histogram(
                    kept_weights, bins=torch.tensor([0, 0.1, 0.5, 0.9, 1, 1.1, 2, 5, 10], dtype=torch.float32)
                )
                .hist.int()
                .tolist(),
            }
        rows.append(row)
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    record = {"time_ns": time.time_ns(), "rank": rank, "pid": os.getpid(), "sequences": rows}
    with (destination / f"rank-{rank}-pid-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
