"""Keep the source recipe's scorer dispatch and corpus-count aggregation."""

import importlib
import json
import math
from collections import defaultdict
from functools import cache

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


def reward_scope(config):
    scope = config.get("asr", {}).get("reward_scope", "joint")
    if scope not in {"joint", "segment_local"}:
        raise ValueError(f"Unknown ASR reward scope: {scope!r}")
    return scope


def score_training_group(config, row, responses, *, extra_info=None):
    """Score a training group jointly, or each segment against its own reference.

    ``segment_local`` scores segment j only against source reference j and the
    greedy trajectory's segment j. Its ``segment_scores`` are the per-segment
    rewards; the group-level numeric keys are their mean and only serve logging.
    """
    if reward_scope(config) == "joint":
        return score_response(config, row, responses, extra_info=extra_info)
    metadata = row["reward_model"].get("source_metadata_json")
    if not metadata or len(metadata) != len(responses):
        raise ValueError("Local reward requires one source reference per response")
    info = dict(extra_info if extra_info is not None else row.get("extra_info", {}) or {})
    baseline = info.pop("greedy_reward", None)
    info.pop("greedy_hyp", None)
    baseline_segments = None if baseline is None else baseline.get("segment_scores")
    if baseline is not None and (baseline_segments is None or len(baseline_segments) != len(responses)):
        raise ValueError("Local reward requires aligned per-segment greedy baselines")
    results = []
    for index, (encoded, response) in enumerate(zip(metadata, responses, strict=True)):
        source = json.loads(encoded)
        reference = source.get("text")
        if not isinstance(reference, str):
            raise ValueError("Local reward source metadata requires a text reference")
        local_info = {**info, **{key: source[key] for key in ("id", "language", "keywords") if key in source}}
        if baseline_segments is not None:
            local_info["greedy_reward"] = baseline_segments[index]
        local_row = {**row, "reward_model": {"ground_truth": reference}}
        results.append(score_response(config, local_row, [response], extra_info=local_info))
    numeric_keys = {key for key in results[0] if all(isinstance(result.get(key), int | float) for result in results)}
    result = {key: math.fsum(item[key] for item in results) / len(results) for key in sorted(numeric_keys)}
    result["segment_scores"] = results
    return result


def segment_advantages(result, baseline):
    """Return r_j - b_j: sampled segment j reward minus greedy segment j reward."""
    segments = result["segment_scores"]
    if baseline is None:
        return [float(item["score"]) for item in segments]
    greedy = baseline.get("segment_scores")
    if greedy is None or len(greedy) != len(segments):
        raise ValueError("Local reward requires aligned per-segment greedy baselines")
    return [float(item["score"]) - float(base["score"]) for item, base in zip(segments, greedy, strict=True)]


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
