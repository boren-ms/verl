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
"""Expose the unchanged ASR data mix through main's raw-prompt dataset contract."""

import logging
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import datasets
import pyarrow as pa
from torch.utils.data import Dataset

from recipe.phimm.data.dataset import audio_augment, create_audio_dataset
from recipe.phimm.utils.audio import set_chunk_load_mode
from verl.audio_source import parse_audio_spec

logger = logging.getLogger(__name__)


def _flatten_data_confs(data_confs):
    if isinstance(data_confs, str | bytes) or not isinstance(data_confs, Sequence):
        return [data_confs]

    flattened = []
    for data_conf in data_confs:
        if isinstance(data_conf, Sequence) and not isinstance(data_conf, str | bytes):
            flattened.extend(_flatten_data_confs(data_conf))
        else:
            flattened.append(data_conf)
    return flattened


def _prepare_data_confs(config, *, is_train):
    """Flatten materialized sources; audio-list generation is an offline operation."""
    sources = config.train_data if is_train else config.val_data
    data_confs = [dict(conf) for conf in _flatten_data_confs(sources)]
    if any(config.get(key) is not None for key in ("random_segment", "random_merge", "svad_segment")):
        raise ValueError(
            "Materialize random segment/merge or SVAD with recipe.phimm.tools.offline_audio before training"
        )
    return data_confs


def _promote_null_feature(feat):
    """Promote ``null``-typed leaves to ``string`` while preserving structure.

    HuggingFace infers ``Value('null')`` / ``List(Value('null'))`` for columns
    (e.g. ``extra_info.keywords``) that are entirely empty/``None`` in a given
    data source. Such a source cannot be concatenated/interleaved with another
    source where the same column carries real strings. This promotes only the
    ``null`` leaves (bare ``null`` values and lists whose element is ``null``),
    recursing into struct/``Features`` dicts to reach nested fields, and leaves
    list-of-struct fields such as the chat ``prompt`` untouched (never turning a
    ``list<struct>`` into a struct-of-lists).
    """
    from datasets import Features, Sequence, Value

    if isinstance(feat, Features):
        return Features({k: _promote_null_feature(v) for k, v in feat.items()})
    if isinstance(feat, dict):
        return {k: _promote_null_feature(v) for k, v in feat.items()}
    if isinstance(feat, Value) and feat.dtype == "null":
        return Value("string")
    if isinstance(feat, Sequence) and isinstance(feat.feature, Value) and feat.feature.dtype == "null":
        return Sequence(Value("string"), length=feat.length)
    if (
        hasattr(datasets, "List")
        and isinstance(feat, datasets.List)
        and isinstance(feat.feature, Value)
        and feat.feature.dtype == "null"
    ):
        return datasets.List(Value("string"))
    if isinstance(feat, list) and len(feat) == 1 and isinstance(feat[0], Value) and feat[0].dtype == "null":
        return [Value("string")]
    return feat


def _align_null_features(data_sets):
    """Cast every dataset so ``null``-typed columns become ``string``-typed.

    Ensures sources with all-empty optional fields (e.g. ``keywords``) share a
    schema with sources that populate them, so ``concatenate_datasets`` /
    ``interleave_datasets`` can align features.
    """
    aligned = []
    for ds in data_sets:
        promoted = _promote_null_feature(ds.features)
        if promoted != ds.features:
            ds = ds.cast(promoted)
        aligned.append(ds)
    return aligned


def _align_source_features(data_sets):
    """Align scalar/list audio and provenance metadata before merging sources."""
    audio_features = [ds.features.get("audio_path") for ds in data_sets]
    if any(
        isinstance(getattr(feature, "feature", None), dict)
        or (isinstance(feature, list) and feature and isinstance(feature[0], dict))
        for feature in audio_features
    ):
        # Arrow cannot combine list-of-struct paths with scalar/list strings.
        data_sets = [audio_augment(ds) if "audio_path" in ds.column_names else ds for ds in data_sets]
    list_audio_fields = {
        name
        for ds in data_sets
        for name, feature in ds.features.items()
        if name.startswith("audio") and isinstance(getattr(feature, "feature", None), datasets.Value)
    }
    list_extra_fields = {
        name: feature
        for ds in data_sets
        for name, feature in ds.features.get("extra_info", {}).items()
        if isinstance(getattr(feature, "feature", None), datasets.Value)
    }
    aligned = []
    for ds in data_sets:
        scalar_fields = sorted(name for name in list_audio_fields if isinstance(ds.features.get(name), datasets.Value))
        scalar_extra_fields = sorted(
            name
            for name in list_extra_fields
            if isinstance(ds.features.get("extra_info", {}).get(name), datasets.Value)
        )
        if scalar_fields or scalar_extra_fields:
            features = ds.features.copy()
            for name in scalar_fields:
                feature = features[name]
                features[name] = datasets.Sequence(datasets.Value("string") if feature.dtype == "null" else feature)
            for name in scalar_extra_fields:
                features["extra_info"][name] = list_extra_fields[name]

            def promote_lists(row, names=tuple(scalar_fields), extra_names=tuple(scalar_extra_fields)):
                result = {name: [row[name]] if row[name] is not None else None for name in names}
                if extra_names:
                    extra = dict(row["extra_info"])
                    for name in extra_names:
                        extra[name] = [extra[name]] if extra[name] is not None else None
                    result["extra_info"] = extra
                return result

            ds = ds.map(
                promote_lists,
                features=features,
            )
        aligned.append(ds)
    aligned = _align_null_features(aligned)
    # Arrow cannot concatenate nested structs with different child fields.
    # Keep parent-group metadata when another source omits those fields.
    features = datasets.Features.from_arrow_schema(pa.unify_schemas([ds.features.arrow_schema for ds in aligned]))
    result = []
    for ds in aligned:
        for name in features:
            if name not in ds.column_names:
                ds = ds.add_column(name, [None] * len(ds))
        if ds.features.arrow_schema != features.arrow_schema:
            ds = ds.cast(features)
        result.append(ds)
    return result


def _collect_datasources(data_sets: Sequence[datasets.Dataset]) -> dict[str, datasets.Dataset]:
    """Return one combined dataset per datasource in first-seen source order."""
    grouped = {}
    for index, ds in enumerate(data_sets):
        if not len(ds):
            logger.warning("Skipping empty training dataset %s; its data_source cannot be inferred.", index)
            continue
        source = ds[0].get("data_source", "default")
        grouped.setdefault(source, []).append(ds)
    return {
        name: datasets.concatenate_datasets(parts) if len(parts) > 1 else parts[0] for name, parts in grouped.items()
    }


def mix_datasets(
    data_sets: Sequence[datasets.Dataset],
    mix: Sequence[Mapping],
    train_batch_size: int | None = None,
    seed: int = 42,
) -> datasets.Dataset:
    """Concatenate ordered groups with independent source budgets and local shuffling."""
    if isinstance(mix, str | bytes) or not isinstance(mix, Sequence) or not mix:
        raise ValueError("data.mix must be a non-empty list of groups.")
    sources = _collect_datasources(data_sets)
    groups = []
    for group_index, group in enumerate(mix):
        context = f"data.mix[{group_index}]"
        if not isinstance(group, Mapping) or set(group) - {"datasource", "shuffle"}:
            raise ValueError(f"{context} must contain datasource and optional shuffle only.")
        entries = group.get("datasource")
        if isinstance(entries, str | bytes) or not isinstance(entries, Sequence) or not entries:
            raise ValueError(f"{context}.datasource must be a non-empty list.")
        if not isinstance(group.get("shuffle", False), bool):
            raise ValueError(f"{context}.shuffle must be a boolean.")
        parts = []
        for source_index, options in enumerate(entries):
            source_context = f"{context}.datasource[{source_index}]"
            if not isinstance(options, Mapping) or set(options) - {
                "name",
                "sample",
                "batch",
                "epoch",
                "shuffle",
                "range",
                "shuffle_seed",
            }:
                raise ValueError(
                    f"{source_context} accepts name, sample, batch, epoch, shuffle, range, and shuffle_seed only."
                )
            name = options.get("name")
            if not isinstance(name, str) or name not in sources:
                raise ValueError(f"{source_context}.name has no non-empty training datasource: {name!r}")
            if not isinstance(options.get("shuffle", False), bool):
                raise ValueError(f"{source_context}.shuffle must be a boolean.")
            budgets = [key for key in ("sample", "batch", "epoch") if options.get(key) is not None]
            if len(budgets) > 1:
                raise ValueError(f"{source_context} must use only one of sample, batch, or epoch.")
            ds = sources[name]
            size = len(ds)
            source_range = options.get("range")
            if source_range is not None:
                if (
                    isinstance(source_range, str | bytes)
                    or not isinstance(source_range, Sequence)
                    or len(source_range) != 2
                    or any(isinstance(bound, bool) or not isinstance(bound, int) for bound in source_range)
                ):
                    raise ValueError(f"{source_context}.range must be [start, end] with integer bounds.")
                start, end = source_range
                if not 0 <= start <= end <= size:
                    raise ValueError(
                        f"{source_context}.range must satisfy 0 <= start <= end <= datasource size ({size})."
                    )
                ds = ds.select(range(start, end) if start < end else [])
                size = len(ds)
            source_seed = options.get("shuffle_seed", seed + group_index + source_index)
            if isinstance(source_seed, bool) or not isinstance(source_seed, int) or source_seed < 0:
                raise ValueError(f"{source_context}.shuffle_seed must be a non-negative integer.")
            count = size
            if budgets:
                key = budgets[0]
                value = options[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"{source_context}.{key} must be a finite non-negative number.")
                if key == "batch":
                    if (
                        isinstance(train_batch_size, bool)
                        or not isinstance(train_batch_size, int)
                        or train_batch_size <= 0
                    ):
                        raise ValueError("data.train_batch_size must be a positive integer for mix batch budgets.")
                    count = value * train_batch_size
                elif key == "epoch":
                    count = size * value
                else:
                    count = value
                if not math.isfinite(count):
                    raise ValueError(f"{source_context}.{key} produces a non-finite row count.")
                count = round(count)
            logger.info("Mix group %s datasource %s: %s => %s rows", group_index, name, size, count)
            if not count:
                continue
            if not size:
                raise ValueError(f"{source_context}.range leaves no rows for a positive sample budget.")
            if options.get("shuffle", False):
                ds = ds.shuffle(seed=source_seed)
            full_passes, remainder = divmod(count, size)
            repeated = [ds] * full_passes
            if remainder:
                repeated.append(ds.select(range(remainder)))
            parts.append(datasets.concatenate_datasets(repeated) if len(repeated) > 1 else repeated[0])
        if not parts:
            logger.warning("Skipping mix group %s: all datasource budgets select zero rows.", group_index)
            continue
        ds = datasets.concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        if group.get("shuffle", False):
            ds = ds.shuffle(seed=seed + group_index)
        groups.append(ds)
    if not groups:
        raise ValueError("No samples remain after applying data.mix budgets.")
    return datasets.concatenate_datasets(groups) if len(groups) > 1 else groups[0]


def _interleave_long_batches(
    ds: datasets.Dataset,
    schedule: Mapping,
    train_batch_size: int | None,
) -> datasets.Dataset:
    """Pack configured heavy sources into periodic batches, strided across AgentLoop workers.

    Pure permutation of ``ds`` (zero dropped rows, zero duplicated rows): every ``period``-th batch
    (0-indexed: ``period - 1, 2 * period - 1, ...``) receives ``heavy_per_batch`` heavy rows placed at
    strided indices ``k * (train_batch_size // heavy_per_batch)`` so that ``TensorDict.chunk(num_workers)``
    maps one heavy prompt per worker, while all other batches in full cycles stay 100% non-heavy.
    Fails closed if heavy rows are insufficient for all full cycles; leftover non-heavy and heavy rows
    after the last full cycle are appended at the tail so ``len(out) == len(ds)``.
    """
    if not isinstance(schedule, Mapping):
        raise ValueError("data.interleaved_long_batch must be a mapping.")
    allowed = {"enable", "sources", "period", "heavy_per_batch"}
    if set(schedule) - allowed:
        raise ValueError(f"data.interleaved_long_batch accepts {sorted(allowed)} only.")
    enabled = schedule.get("enable", False)
    if not isinstance(enabled, bool):
        raise ValueError("data.interleaved_long_batch.enable must be a boolean.")
    if not enabled:
        return ds
    if isinstance(train_batch_size, bool) or not isinstance(train_batch_size, int) or train_batch_size <= 0:
        raise ValueError("data.train_batch_size must be a positive integer for interleaved_long_batch.")
    sources = schedule.get("sources")
    if (
        isinstance(sources, str | bytes)
        or not isinstance(sources, Sequence)
        or not sources
        or any(not isinstance(name, str) or not name for name in sources)
    ):
        raise ValueError("data.interleaved_long_batch.sources must be a non-empty list of datasource names.")
    period = schedule.get("period")
    heavy_per_batch = schedule.get("heavy_per_batch")
    for field_name, val in (("period", period), ("heavy_per_batch", heavy_per_batch)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"data.interleaved_long_batch.{field_name} must be an integer >= 1.")
    if heavy_per_batch > train_batch_size or train_batch_size % heavy_per_batch != 0:
        raise ValueError(
            "data.interleaved_long_batch.heavy_per_batch must evenly divide data.train_batch_size "
            f"(got {heavy_per_batch} and {train_batch_size})."
        )
    short_per_cycle = (period - 1) * train_batch_size + (train_batch_size - heavy_per_batch)
    if short_per_cycle <= 0:
        raise ValueError(
            "data.interleaved_long_batch requires non-heavy slots in each cycle "
            f"(period={period}, heavy_per_batch={heavy_per_batch}, train_batch_size={train_batch_size})."
        )

    heavy_set = set(sources)
    data_sources = ds["data_source"]
    heavy_indices = [i for i, name in enumerate(data_sources) if name in heavy_set]
    short_indices = [i for i, name in enumerate(data_sources) if name not in heavy_set]
    if not heavy_indices:
        raise ValueError(f"data.interleaved_long_batch.sources matched 0 rows: {sorted(heavy_set)}")
    if not short_indices:
        raise ValueError("data.interleaved_long_batch requires non-heavy rows alongside heavy sources.")

    stride = train_batch_size // heavy_per_batch
    heavy_slots = {k * stride for k in range(heavy_per_batch)}
    n_cycles = len(short_indices) // short_per_cycle
    if n_cycles == 0:
        raise ValueError(
            f"Not enough non-heavy rows ({len(short_indices)}) for one interleaved cycle ({short_per_cycle})."
        )
    required_heavy = n_cycles * heavy_per_batch
    if len(heavy_indices) < required_heavy:
        raise ValueError(
            f"Not enough heavy rows ({len(heavy_indices)}) for {n_cycles} full cycles (need at least {required_heavy})."
        )

    order = []
    short_pos = 0
    heavy_pos = 0
    pure_short = (period - 1) * train_batch_size
    for _ in range(n_cycles):
        order.extend(short_indices[short_pos : short_pos + pure_short])
        short_pos += pure_short
        for slot in range(train_batch_size):
            if slot in heavy_slots:
                order.append(heavy_indices[heavy_pos])
                heavy_pos += 1
            else:
                order.append(short_indices[short_pos])
                short_pos += 1
    if short_pos < len(short_indices):
        order.extend(short_indices[short_pos:])
    if heavy_pos < len(heavy_indices):
        order.extend(heavy_indices[heavy_pos:])
    return ds.select(order)


def _combine_datasets(data_sets, config, *, is_train):
    """Apply ordered training mix budgets or concatenate unbudgeted sources."""
    if not is_train or config.get("mix") is None:
        return datasets.concatenate_datasets(data_sets)
    if config.get("shuffle", False):
        raise ValueError("Set data.shuffle=false when using data.mix to preserve ordered mix groups.")
    # Preserve the source's effective seed: data.seed=null (or 0) uses 42.
    ds = mix_datasets(data_sets, config.mix, config.train_batch_size, seed=config.get("seed") or 42)
    schedule = config.get("interleaved_long_batch")
    if schedule is not None:
        ds = _interleave_long_batches(ds, schedule, config.train_batch_size)
    return ds


def group_validation_rows(rows):
    """Match LongAudioGroupedRewardManager's source/parent and segment ordering."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        info = row.get("extra_info") or {}
        parent = info.get("parent_audio_path") or info.get("audio_path")
        parent = str(parent).split("#", 1)[0] if parent else f"__row_{index}__"
        groups[(row["data_source"], parent)].append(index)

    def order(index):
        start = (rows[index].get("extra_info") or {}).get("seg_start")
        try:
            return (float(start) if start is not None else 0.0, index)
        except (TypeError, ValueError):
            return (0.0, index)

    return [sorted(indices, key=order) for indices in groups.values()]


class ASRDataset(Dataset):
    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        is_train = config.get("train_data") is not None and data_files == config.train_files
        self.prompt_key = config.get("prompt_key", "prompt")
        set_chunk_load_mode(config.get("chunk_load_mode") or "indexed")

        data_confs = _prepare_data_confs(config, is_train=is_train)
        data_sets = [create_audio_dataset(**{**conf, "version": config.version}) for conf in data_confs]
        data_sets = _align_source_features(data_sets)
        self.ds = _combine_datasets(data_sets, config, is_train=is_train)
        if max_samples > 0:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))
        self.groups = None if is_train else group_validation_rows(self.ds)

    def __len__(self):
        return len(self.ds) if self.groups is None else len(self.groups)

    def __getitem__(self, index):
        indices = [index] if self.groups is None else self.groups[index]
        rows = [self.ds[i] for i in indices]
        row = dict(rows[0])
        if isinstance(row.get("audio_path"), list):
            row.pop("audio", None)
        segments = []
        for item in rows:
            paths = item.get("audio_path")
            info = item.get("extra_info") or {}
            references = info.get("segment_reference_texts")
            # Schema alignment adds null fields to sources without references.
            # Validate populated metadata; null carries no reference context.
            if references is not None and (
                not isinstance(paths, list)
                or not isinstance(references, list)
                or len(references) != len(paths)
                or any(not isinstance(text, str) for text in references)
            ):
                raise ValueError("segment_reference_texts must contain one string per audio path")
            source = dict(item)
            if isinstance(paths, list):
                source.pop("audio", None)
            fields = {
                key: value
                for key, value in source.items()
                if key != "extra_info"
                and (key == "audio" or key not in row or not (value is row[key] or value == row[key]))
            }
            shared_info = row.get("extra_info") or {}
            overrides = {
                key: value
                for key, value in info.items()
                if key not in shared_info or not (value is shared_info[key] or value == shared_info[key])
            }
            if overrides:
                fields["extra_info"] = overrides
            if isinstance(paths, list):
                if not paths or any(not isinstance(path, str | dict) or not path for path in paths):
                    raise ValueError("ASR audio_path lists must contain at least one non-empty path")
                for i, path in enumerate(paths):
                    if isinstance(path, dict):
                        parse_audio_spec(path)
                    segment = {**fields, "audio_path": path}
                    if references is not None:
                        segment["asr_reference_text"] = references[i]
                    segments.append(segment)
            else:
                segment = fields
                if paths is not None:
                    segment["audio_path"] = paths
                segments.append(segment)
        row["raw_prompt"] = row[self.prompt_key]
        row["index"] = index
        row["asr_segments"] = segments
        row["asr_validate"] = self.groups is not None
        row["agent_name"] = "asr"
        return row
