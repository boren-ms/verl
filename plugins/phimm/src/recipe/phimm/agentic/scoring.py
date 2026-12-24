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
"""Keep the source recipe's scorer dispatch and corpus-count aggregation."""

import importlib
import json
import logging
import re
from collections import defaultdict
from functools import cache
from math import isfinite

import numpy as np

CORAAL_SUBSETS = ("ATL", "DCA", "DCB", "DTA", "LES", "PRV", "ROC", "VLD")


@cache
def load_score_function(path, name):
    module = importlib.import_module(path.removesuffix(".py").replace("/", "."))
    return getattr(module, name)


def validate_score_sources(config, data_sources):
    """Reject missing scorer routes before any training trajectories are produced."""
    registrations = config.get("rewards", {})
    mapping = config.get("reward_map", {})
    missing = [source for source in set(data_sources) if mapping.get(source, source) not in registrations]
    if missing:
        raise ValueError(f"No scorer for data sources: {sorted(missing, key=repr)!r}")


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
    prefixes = {
        "n_": "p_",
        "nb_": "pb_",
        "nu_": "pu_",
        "dter_n_": "dter_p_",
        "eer_n_": "eer_p_",
        "nc_": "pc_",
        "lb_n_": "lb_p_",
    }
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
    metrics.update(aggregate_coraal_subset_rates(data_sources, extra_infos))
    keys = (
        "val-core/earnings21/p_err/mean@1",
        "val-core/earnings22/p_err/mean@1",
        "val-core/coraal/macro_p_err/mean@1",
    )
    if all(key in metrics for key in keys):
        metrics["val-core/openlong/macro_p_err/mean@1"] = sum(metrics[key] for key in keys) / len(keys)
    return metrics


def coraal_subset(detail):
    """Parse the CORAAL subset from extra_info.id."""
    try:
        detail = json.loads(detail) if isinstance(detail, str) else detail
    except ValueError:
        return None
    info = detail.get("extra_info", {}) if isinstance(detail, dict) else {}
    if not isinstance(info, dict):
        return None
    identifier = info.get("id")
    if isinstance(identifier, str):
        match = re.match(r"coraal_([A-Z]{3})_", identifier, re.IGNORECASE)
        if match and match[1].upper() in CORAAL_SUBSETS:
            return match[1].upper()
    return None


def aggregate_coraal_subset_rates(data_sources, extra_infos):
    """Report CORAAL subset WER and its eight-subset mean as fractions."""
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
                "Omitting CORAAL macro WER: all eight subsets with nonempty references are required "
                "(%d unknown rows, observed subsets: %s); pooled CORAAL WER is still available",
                unknown_rows,
                sorted(subsets),
            )
        else:
            metrics["val-core/coraal/macro_p_err/mean@1"] = sum(
                errors / refs for errors, refs in subsets.values()
            ) / len(CORAAL_SUBSETS)
    return metrics


def baseline_error_rates(metrics, baseline):
    """Compare like-named pooled or macro rates to a saved baseline."""
    result = {}
    for suite, spec in (baseline or {}).get("suites", {}).items():
        metric, rates = spec["metric"], spec["rates"]
        if not rates:
            continue
        targets = []
        for source, reference in rates.items():
            result[f"val-baseline/{source}/{metric}/mean@1"] = reference
            source_metric = "p_err" if metric == "macro_p_err" and source not in {"coraal", "openlong"} else metric
            target = metrics.get(f"val-core/{source}/{source_metric}/mean@1")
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
        if key == "segcf_d":
            metrics[f"reward-aux/{key}/var"] = float(np.var(numeric_values))
        if key in {"segcf_extra_seconds", "segcf_extra_score_calls"}:
            metrics[f"reward-aux/{key}/sum"] = float(np.sum(numeric_values))
    return metrics
