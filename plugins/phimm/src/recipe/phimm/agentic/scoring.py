"""Keep the source recipe's scorer dispatch and corpus-count aggregation."""

import importlib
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


def ctc_monitor_metrics(records: list[dict]) -> dict[str, float]:
    """Report each sampled trajectory once, with reward-delta sign semantics."""
    if not any("ctc_delta" in record for record in records):
        return {}
    metrics = {"ctc-monitor/sample_count": len(records)}
    for name, key in (("wer_reward", "wer_reward"), ("acoustic_reward", "ctc_reward")):
        values = [record.get(key, record["score"] if key == "wer_reward" else 0.0) for record in records]
        metrics[f"ctc-monitor/{name}/mean"] = float(np.mean(values))
        metrics[f"ctc-monitor/{name}/variance"] = float(np.var(values))
    english = [record for record in records if "ctc_delta" in record]
    metrics["ctc-monitor/english_sample_count"] = len(english)
    for name, key in (("delta_clip", "ctc_delta_clipped"), ("score_clip", "ctc_clipped")):
        clipped = [record for record in english if record.get(key, 0)]
        metrics[f"ctc-monitor/{name}_count"] = len(clipped)
        metrics[f"ctc-monitor/{name}_fraction"] = len(clipped) / len(english)
        if clipped:
            # wer_delta is sample WER *reward* minus greedy WER reward.
            # A zero WER delta is not a same-sign pair; keep it in the denominator.
            metrics[f"ctc-monitor/{name}_reward_sign_agreement"] = sum(
                record["ctc_delta"] * record["wer_delta"] > 0 for record in clipped
            ) / len(clipped)
            metrics[f"ctc-monitor/{name}_wer_zero_fraction"] = sum(
                record["wer_delta"] == 0 for record in clipped
            ) / len(clipped)
    return metrics
