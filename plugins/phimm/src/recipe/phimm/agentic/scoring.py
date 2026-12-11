"""Keep the source recipe's scorer dispatch and corpus-count aggregation."""

import importlib
import json
import logging
import re
from collections import defaultdict
from functools import cache
from math import isfinite

import numpy as np

OPENLONG_SOURCES = ("earnings21", "earnings22", "coraal")
CORAAL_SUBSETS = ("ATL", "DCA", "DCB", "DTA", "LES", "PRV", "ROC", "VLD")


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
        normalized_source = source.casefold().replace("-", "_")
        candidates = []
        for prefix, target in mapping.items():
            if registrations.get(target, {}).get("name") != "openasr_en_eval":
                continue
            prefix = prefix.casefold().replace("-", "_")
            if normalized_source == prefix or normalized_source.startswith(prefix + "_"):
                candidates.append((len(prefix), target))
        if candidates:
            name = max(candidates)[1]
    if name not in registrations:
        raise ValueError(f"No scorer for {source!r}")
    spec = registrations[name]
    fn = load_score_function(spec["path"], spec["name"])
    info = dict(extra_info if extra_info is not None else row.get("extra_info", {}) or {})
    return fn(
        solution_str=response,
        ground_truth=row["reward_model"]["ground_truth"],
        extra_info=info,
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
                    if source == "coraal" and name == "p_err":
                        section, name = "val-aux", "pooled_p_err"
                    metrics[f"{section}/{source}/{name}/mean@1"] = value / denominator
    metrics.update(aggregate_openlong_rates(data_sources, extra_infos, metrics))
    return metrics


def coraal_subset(detail):
    """Find CORAAL region in explicit metadata, parent IDs or ZIP audio paths."""
    try:
        detail = json.loads(detail) if isinstance(detail, str) else detail
    except ValueError:
        return None
    info = detail.get("extra_info", {}) if isinstance(detail, dict) else {}
    if not isinstance(info, dict):
        return None
    subset = info.get("subset")
    if isinstance(subset, str) and subset.upper() in CORAAL_SUBSETS:
        return subset.upper()
    for key in ("id", "parent_audio_path", "audio_path"):
        values = info.get(key, [])
        for value in values if isinstance(values, list) else [values]:
            if isinstance(value, str):
                match = re.search(r"(?:^|[/_])coraal[/_]([A-Z]{3})(?:[/_]|$)", value, re.IGNORECASE)
                if match and match[1].upper() in CORAAL_SUBSETS:
                    return match[1].upper()
    return None


def aggregate_openlong_rates(data_sources, extra_infos, pooled_metrics):
    """Report eight-subset CORAAL and three-corpus OpenLong means as fractions."""
    metrics = {}
    subsets = defaultdict(lambda: [0, 0])
    unknown_rows = 0
    for index, source in enumerate(data_sources):
        if source != "coraal":
            continue
        detail = extra_infos.get("asr_detail", [None] * len(data_sources))[index]
        subset = coraal_subset(detail)
        if subset is None:
            unknown_rows += 1
            continue
        subsets[subset][0] += extra_infos["n_err"][index]
        subsets[subset][1] += extra_infos["n_ref"][index]
    if "coraal" in data_sources:
        for subset, (errors, references) in subsets.items():
            if references > 0:
                metrics[f"val-aux/coraal_{subset}/p_err/mean@1"] = errors / references
        if unknown_rows or set(subsets) != set(CORAAL_SUBSETS) or any(refs <= 0 for _, refs in subsets.values()):
            logging.getLogger(__name__).warning(
                "Omitting CORAAL/OpenLong macro WER: all eight subsets with nonempty references are required "
                "(%d unknown rows, observed subsets: %s); pooled CORAAL WER is still available",
                unknown_rows,
                sorted(subsets),
            )
        else:
            metrics["val-core/coraal/p_err/mean@1"] = sum(errors / refs for errors, refs in subsets.values()) / len(
                CORAAL_SUBSETS
            )
    combined = {**pooled_metrics, **metrics}
    keys = [f"val-core/{source}/p_err/mean@1" for source in OPENLONG_SOURCES]
    if all(key in combined for key in keys):
        metrics["val-core/openlong/p_err/mean@1"] = sum(combined[key] for key in keys) / len(keys)
    pooled_keys = keys[:2] + ["val-aux/coraal/pooled_p_err/mean@1"]
    if all(key in pooled_metrics for key in pooled_keys):
        metrics["val-aux/openlong/pooled_coraal_p_err/mean@1"] = sum(pooled_metrics[key] for key in pooled_keys) / len(
            pooled_keys
        )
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
