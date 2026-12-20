"""Group advantages with independent normalization and invalid-output masking (600 s RL v2).

Each prompt (``traj_uid``) has n sampled windows scored against one concurrent greedy window.
Only samples whose window parsed (no ``unparsed``/``bad_time``/``truncated``) count:

    A_i = (score_i - mean_valid) / max(std_valid, std_floor)     for valid i
    A_i = 0 and the whole response masked                         for invalid i

``std_valid`` is the population std (ddof=0) of the group's valid scores, as in the learnability
probe the floor was set from. A group is skipped -- every sample masked, so it adds no PG, KL or
token to the loss denominator -- when its greedy window is invalid, it has fewer than ``min_valid``
valid samples, or its valid scores are all equal (std <= ``zero_std``).

``normalize=False`` replaces the kept advantages with score minus greedy score without changing
the group gates. ``mask_invalid=False`` instead uses all sampled scores for group statistics and
gradients, skipping only zero-variance groups, including when the greedy window is invalid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdvantageConfig:
    mode: str | None = None
    std_floor: float = 0.005
    min_valid: int = 2
    zero_std: float = 1e-9
    debug_dump_dir: str | None = None
    # Smoke-only fault injection (0 = off), applied per step in group order of first appearance:
    # the first groups lose every sample (invalid), the next get equal scores (zero std), and the
    # next ones lose their first sample each (single invalid samples inside an updated group).
    debug_invalid_groups: int = 0
    debug_zero_std_groups: int = 0
    debug_invalid_samples: int = 0
    normalize: bool = True
    mask_invalid: bool = True

    def __post_init__(self):
        if self.mode not in (None, "valid_group"):
            raise ValueError(f"Unknown asr.moss.advantage.mode {self.mode!r}")
        if not self.std_floor > 0:
            raise ValueError("std_floor must be positive")
        if self.min_valid < 2:
            raise ValueError("min_valid must be at least 2 for a std")


def valid_group_advantages(
    uids: list[str],
    scores: list[float],
    valid: list[bool],
    greedy_valid: list[bool],
    config: AdvantageConfig,
    *,
    greedy_scores: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-sample advantage and keep flag (False = mask the whole response), plus step statistics."""
    n = len(uids)
    if not (len(scores) == len(valid) == len(greedy_valid) == n):
        raise ValueError("uids, scores, valid and greedy_valid must have the same length")
    if not config.normalize and (greedy_scores is None or len(greedy_scores) != n):
        raise ValueError("Unnormalized ReMax advantages need one greedy score per sample")
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    adv = np.zeros(n, dtype=np.float64)
    keep = np.zeros(n, dtype=bool)
    groups: dict[str, list[int]] = {}
    for i, uid in enumerate(uids):
        groups.setdefault(uid, []).append(i)

    reasons = {"greedy_invalid": 0, "too_few_valid": 0, "zero_std": 0}
    stds, floor_hit, used = [], 0, 0
    for rows in groups.values():
        rows, std = np.asarray(rows), None
        if len({bool(greedy_valid[i]) for i in rows}) != 1:
            raise ValueError("Samples of one group disagree on the greedy validity")
        good = rows[valid[rows]] if config.mask_invalid else rows
        if len(good) >= (2 if config.mask_invalid else 1):
            if not np.all(np.isfinite(scores[good])):
                raise ValueError(f"Non-finite score among valid samples: {scores[good].tolist()}")
            std = float(scores[good].std())
            stds.append(std)
        if config.mask_invalid and not greedy_valid[rows[0]]:
            reasons["greedy_invalid"] += 1
            continue
        if config.mask_invalid and len(good) < config.min_valid:
            reasons["too_few_valid"] += 1
            continue
        if std <= config.zero_std:
            reasons["zero_std"] += 1
            continue
        used += 1
        floor_hit += config.normalize and std < config.std_floor
        if config.normalize:
            adv[good] = (scores[good] - scores[good].mean()) / max(std, config.std_floor)
        else:
            baseline = np.asarray([greedy_scores[index] for index in good], dtype=np.float64)
            if not np.all(np.isfinite(baseline)) or not np.all(baseline == baseline[0]):
                raise ValueError("Samples of one group need the same finite greedy score")
            adv[good] = scores[good] - baseline
        keep[good] = True

    n_groups = len(groups)
    skipped = sum(reasons.values())
    stats = {
        "moss_v2/groups": float(n_groups),
        "moss_v2/skipped_group_frac": skipped / n_groups if n_groups else float("nan"),
        **{f"moss_v2/skipped_{k}_frac": v / n_groups if n_groups else float("nan") for k, v in reasons.items()},
        # Among updated groups: share whose valid std is below the floor (advantages shrunk by it).
        "moss_v2/floor_hit_frac": floor_hit / used if used else float("nan"),
        "moss_v2/valid_std/mean": float(np.mean(stds)) if stds else float("nan"),
        "moss_v2/valid_std/median": float(np.median(stds)) if stds else float("nan"),
        "moss_v2/invalid_frac": float(np.mean(~valid)) if n else float("nan"),
        "moss_v2/kept_sample_frac": float(np.mean(keep)) if n else float("nan"),
        "moss_v2/adv_abs/mean": float(np.abs(adv[keep]).mean()) if keep.any() else float("nan"),
        "moss_v2/adv_abs/max": float(np.abs(adv[keep]).max()) if keep.any() else float("nan"),
    }
    return adv, keep, stats


def inject_faults(uids: list[str], scores: list[float], valid: list[bool], config: AdvantageConfig):
    """Smoke-only: copies of ``scores``/``valid`` with the configured faults, and the touched rows."""
    scores, valid, touched = list(scores), list(valid), set()
    groups: dict[str, list[int]] = {}
    for i, uid in enumerate(uids):
        groups.setdefault(uid, []).append(i)
    order = list(groups.values())
    a, b = config.debug_invalid_groups, config.debug_invalid_groups + config.debug_zero_std_groups
    for rows in order[:a]:
        for i in rows:
            valid[i] = False
            touched.add(i)
    for rows in order[a:b]:
        mean = float(np.mean([scores[i] for i in rows]))
        for i in rows:
            scores[i] = mean
            touched.add(i)
    for rows in order[b : b + config.debug_invalid_samples]:
        valid[rows[0]] = False
        touched.add(rows[0])
    return scores, valid, touched
