"""Keep the source recipe's scorer dispatch and corpus-count aggregation."""

import importlib
import math
from collections import defaultdict
from functools import cache
from math import isfinite

import numpy as np


@cache
def load_score_function(path, name):
    module = importlib.import_module(path.removesuffix(".py").replace("/", "."))
    return getattr(module, name)


def score_response(config, row, response, *, extra_info=None):
    """Dispatch through the shared reward map and registry in both modes."""
    registrations = config.get("rewards", {})
    mapping = config.get("reward_map", {})
    source = row["data_source"]
    name = mapping.get(source, source)
    if name not in registrations:
        raise ValueError(f"No scorer for {source!r}")
    spec = registrations[name]
    fn = load_score_function(spec["path"], spec["name"])
    return fn(
        solution_str=response,
        ground_truth=row["reward_model"]["ground_truth"],
        extra_info=dict(extra_info if extra_info is not None else row.get("extra_info", {}) or {}),
        **dict(spec.get("reward_kwargs", {})),
    )


SEGMENT_REWARD_SCORER = ("recipe/phimm/reward/asr_vote.py", "compute_score")


SEGMENT_REWARD_MODES = ("shared", "aligned", "duration_weighted")


def segment_reward_options(config):
    """Return validated ``asr.segment_reward`` options, or None for the shared reward.

    ``shared`` gives every segment the parent reward (the original behavior).
    ``aligned`` credits each segment with its own errors from one parent
    alignment. ``duration_weighted`` scales the parent reward by
    ``k * d_i / sum(d)`` from the segments' audio durations.
    """
    asr = config.get("asr") if hasattr(config, "get") else getattr(config, "asr", None)
    options = (asr or {}).get("segment_reward", {}) or {}
    mode = options.get("mode", "shared")
    if mode not in SEGMENT_REWARD_MODES:
        raise ValueError(f"asr.segment_reward.mode must be one of {SEGMENT_REWARD_MODES}; got {mode!r}")
    if mode == "shared":
        return None
    from recipe.phimm.reward.segment_credit import DELETION_MODES

    alpha = float(options.get("alpha", 1.0))
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("asr.segment_reward.alpha must be in [0, 1]")
    deletion = options.get("deletion", "adjacent")
    if deletion not in DELETION_MODES:
        raise ValueError(f"asr.segment_reward.deletion must be one of {DELETION_MODES}; got {deletion!r}")
    acc_clip = [float(value) for value in options.get("acc_clip", [-1.0, 1.0])]
    if len(acc_clip) != 2 or acc_clip[0] > acc_clip[1]:
        raise ValueError("asr.segment_reward.acc_clip must be [low, high] with low <= high")
    return {"mode": mode, "alpha": alpha, "deletion": deletion, "acc_clip": acc_clip}


def duration_weights(durations):
    """Return ``k * d_i / sum(d)``: mean one, one for a single segment."""
    durations = [float(duration) for duration in durations]
    if not durations or any(not math.isfinite(d) or d <= 0 for d in durations):
        raise ValueError(f"Duration-weighted segment reward requires positive durations; got {durations}")
    total = sum(durations)
    return [len(durations) * duration / total for duration in durations]


def segment_reward_scores(config, row, texts, extra_info, options, *, greedy=False):
    """Score segments against their greedy segments, or return greedy segment measures.

    Only the delta-vote asr_vote scorer is supported: its greedy baseline scores
    zero, so each segment's reward is already its advantage over its own greedy
    segment and the shared ReMax baseline stays valid.
    """
    from recipe.phimm.reward.segment_credit import segment_measures, segment_vote_scores

    source = row["data_source"]
    name = config.get("reward_map", {}).get(source, source)
    spec = config.get("rewards", {})[name]
    if (spec["path"], spec["name"]) != SEGMENT_REWARD_SCORER:
        raise ValueError(f"asr.segment_reward requires the asr_vote scorer; {source!r} uses {spec['path']}")
    kwargs = dict(spec.get("reward_kwargs", {}))
    kwargs["measures"] = {key: dict(value or {}) for key, value in (kwargs.get("measures") or {}).items()}
    kwargs["extra_info"] = dict(extra_info or {})
    ground_truth = row["reward_model"]["ground_truth"]
    common = {"deletion": options["deletion"], "acc_clip": options["acc_clip"]}
    if greedy:
        return segment_measures(texts, ground_truth, **common, **kwargs)
    baseline = (extra_info or {}).get("greedy_reward") or {}
    if "segment_measures" not in baseline:
        raise ValueError("asr.segment_reward requires per-segment greedy measures (adv_estimator=remax)")
    return segment_vote_scores(texts, ground_truth, baseline["segment_measures"], **common, **kwargs)


def aggregate_error_rates(data_sources, extra_infos):
    """Use sum(errors)/sum(reference units), never mean(utterance WER)."""
    totals = defaultdict(lambda: defaultdict(float))
    prefixes = {"n_": "p_", "nb_": "pb_", "nu_": "pu_", "dter_n_": "dter_p_", "eer_n_": "eer_p_", "nc_": "pc_"}
    for i, source in enumerate(data_sources):
        for key, values in extra_infos.items():
            value = values[i]
            if value is not None and isinstance(value, int | float):
                totals[source][key] += value
    metrics = {}
    for source, counts in totals.items():
        for prefix, output_prefix in prefixes.items():
            denominator = counts.get(prefix + "ref", 0)
            if denominator <= 0:
                continue
            for key, value in counts.items():
                if key.startswith(prefix) and key != prefix + "ref":
                    name = output_prefix + key[len(prefix) :]
                    section = "val-core" if name.endswith(("p_err", "pb_err")) else "val-aux"
                    metrics[f"{section}/{source}/{name}/mean@1"] = value / denominator
    return metrics


def baseline_error_rates(metrics, baseline):
    """Compare corpus rates and complete equal-dataset suites to a saved baseline."""
    result = {}
    for suite, spec in (baseline or {}).get("suites", {}).items():
        metric, rates = spec["metric"], spec["rates"]
        if not rates:
            continue
        targets = []
        for source, reference in rates.items():
            result[f"val-baseline/{source}/{metric}/mean@1"] = reference
            target = metrics.get(f"val-core/{source}/{metric}/mean@1")
            if target is None or not isfinite(target):
                continue
            targets.append(target)
            if reference > 0:
                result[f"val-aux/{source}/{metric}_rr/mean@1"] = 1 - target / reference
        reference_mean = sum(rates.values()) / len(rates)
        result[f"val-baseline/{suite}/{metric}/mean@1"] = reference_mean
        # Missing datasets must never silently become an official suite mean.
        if len(targets) == len(rates):
            target_mean = sum(targets) / len(targets)
            result[f"val-core/{suite}/{metric}/mean@1"] = target_mean
            if reference_mean > 0:
                result[f"val-core/{suite}/{metric}_rr/mean@1"] = 1 - target_mean / reference_mean
    return result


# Reused from the source branch: verl/trainer/ppo/ray_trainer.py.
def _compute_reward_metrics(reward_extra_infos: dict[str, list]) -> dict[str, float]:
    """Aggregate reward means into core, delta, and vote tracking namespaces."""
    metrics = {}
    for key, values in reward_extra_infos.items():
        numeric_values = np.asarray(
            [value for value in values if isinstance(value, bool | int | float | np.bool_ | np.number)],
            dtype=np.float64,
        )
        numeric_values = numeric_values[np.isfinite(numeric_values)]
        if numeric_values.size == 0:
            continue
        if key.startswith("d_"):
            metrics[f"reward-delta/{key.removeprefix('d_')}/mean"] = float(np.mean(numeric_values))
        elif key.startswith("v_"):
            metrics[f"reward-vote/{key.removeprefix('v_')}/mean"] = float(np.mean(numeric_values))
        else:
            metrics[f"reward-core/{key}/mean"] = float(np.mean(numeric_values))
        metrics[f"reward-aux/{key}/std"] = float(np.std(numeric_values))
        metrics[f"reward-aux/{key}/max"] = float(np.max(numeric_values))
        metrics[f"reward-aux/{key}/min"] = float(np.min(numeric_values))
    return metrics
