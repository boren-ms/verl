# Copyright 2026 Individual Contributor: Bo Ren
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

"""JSONL loading and transforms required by Base3a training and validation."""

import gzip
import json
import os
from pathlib import Path

import blobfile as bf
import numpy as np
import pyarrow as pa
import pyarrow.json as pjson
from datasets import Dataset, concatenate_datasets
from omegaconf import OmegaConf

from recipe.phimm.data.prompts import get_task_output, get_task_prompt, resolve_language
from recipe.phimm.utils.shared import (
    all_rank_print,
    dist_state,
    rank_print,
)
from verl.audio_source import (
    AUDIO_AUGMENT_FIELDS,
    canonical_audio_spec,
    parse_audio_spec,
    sample_audio_settings,
)


def jsonl_dataset(jsonl_paths, **kwargs):
    """Load a JSONL dataset from the specified paths.

    Supports both plain ``.jsonl`` files and gzip-compressed ``.jsonl.gz`` files.
    ``jsonl_block_size`` can increase Arrow's read block for large parent rows.
    """

    parse_options = pjson.ParseOptions(
        explicit_schema=pa.schema([pa.field("keywords", pa.list_(pa.string()))]),
        unexpected_field_behavior="infer",
    )
    # Parent rows with all preceding histories can exceed Arrow's default 1 MiB block.
    read_options = pjson.ReadOptions(block_size=kwargs.get("jsonl_block_size", 1024 * 1024))

    def load_jsonl(file_path):
        with bf.BlobFile(file_path, "rb") as file_obj:
            if file_path.endswith(".gz"):
                with gzip.GzipFile(fileobj=file_obj, mode="rb") as gz:
                    return Dataset(pjson.read_json(gz, parse_options=parse_options, read_options=read_options))
            return Dataset(pjson.read_json(file_obj, parse_options=parse_options, read_options=read_options))

    return _load_expanded_datasets(jsonl_paths, ext=("jsonl", "jsonl.gz"), load_fn=load_jsonl)


def _has_glob_pattern(file_path):
    return any(char in file_path for char in "*?[")


def _expand_paths(file_paths, ext="parquet"):
    exts = (ext,) if isinstance(ext, str) else tuple(ext)
    expanded_files = []
    for file_path in file_paths:
        file_path = os.path.expanduser(str(file_path))
        if _has_glob_pattern(file_path):
            matches = sorted(bf.glob(file_path))
        elif bf.isdir(file_path):
            matches = []
            for e in exts:
                matches.extend(bf.glob(bf.join(file_path, f"*.{e}")))
            matches = sorted(matches)
        elif bf.exists(file_path):
            matches = [file_path]
        else:
            matches = []
        if not matches:
            raise FileNotFoundError(f"No {'/'.join(exts)} files matched: {file_path}")
        expanded_files.extend(matches)
    return expanded_files


def _load_expanded_datasets(file_paths, ext, load_fn):
    data_files = [file_paths] if isinstance(file_paths, str) else file_paths
    datasets = [load_fn(file_path) for file_path in _expand_paths(data_files, ext=ext)]
    if len(datasets) <= 1:
        return datasets[0]
    try:
        return concatenate_datasets(datasets)
    except ValueError as e:
        rank_print(f"[WARN] concatenate_datasets failed ({e}); retrying with pyarrow permissive promotion")
        tables = [ds.data.table if hasattr(ds.data, "table") else ds._data.table for ds in datasets]
        merged = pa.concat_tables(tables, promote_options="permissive")
        return Dataset(merged)


def get_num_proc(num_proc):
    if num_proc == "auto":
        n_cpu = os.cpu_count()
        n_proc = max(dist_state().num_processes, 2)
        num_proc = int(n_cpu / n_proc)
    return num_proc


def pop_map_kwargs(kwargs):
    output = {}
    streaming = kwargs.get("streaming", False)
    if (num_proc := kwargs.pop("num_proc", None)) and not streaming:
        output["num_proc"] = get_num_proc(num_proc)
    if remove_columns := kwargs.pop("remove_columns", None):
        output["remove_columns"] = remove_columns
    if batch_size := kwargs.pop("batch_size", None):
        output["batch_size"] = batch_size
    return output


def audio_augment(ds, **kwargs):
    """Sample fixed augmentation settings per source during dataset preparation."""
    map_kwargs = pop_map_kwargs(kwargs)
    seed = kwargs.pop("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("audio_augment seed must be a nonnegative integer")
    kwargs = {
        key: OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
        for key, value in kwargs.items()
    }
    unsupported = set(kwargs) - AUDIO_AUGMENT_FIELDS - {"start", "end"}
    if unsupported:
        raise ValueError(f"Unsupported audio_augment requirements: {sorted(unsupported)}")
    # Validate settings even for an empty dataset, before any audio I/O.
    parse_audio_spec(json.dumps({"audio_path": "validation", **kwargs}))
    audio_fields = ("audio_path", "audio_file", "audio_chunk")
    if not any(field in ds.column_names for field in audio_fields):
        raise ValueError("audio_augment requires an audio_path, audio_file or audio_chunk column")

    def prepare_source(source, rng):
        if not isinstance(source, str | dict) or not source:
            raise ValueError("audio_augment requires non-empty audio_path strings or dictionaries")
        spec = parse_audio_spec(source)
        if spec is None:
            spec = {"audio_path": source}
        result = {**spec, **kwargs}
        settings = sample_audio_settings(
            {key: value for key, value in result.items() if key in AUDIO_AUGMENT_FIELDS}, rng
        )
        result.update(settings)
        return canonical_audio_spec(parse_audio_spec(result))

    def map_fn(row, index):
        # Stable across map worker counts and independent of rollout worker RNG.
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        # Match load_raw_audio's per-row fallback for heterogeneous manifests.
        paths = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
        if isinstance(paths, list):
            if not paths:
                raise ValueError("audio_augment requires a non-empty audio_path list")
            return {"audio_path": [prepare_source(path, rng) for path in paths]}
        return {"audio_path": [prepare_source(paths, rng)]}

    return ds.map(map_fn, with_indices=True, **map_kwargs, desc="Sampling audio augmentation settings")


def merge_kwargs(*args):
    """Merge two dictionaries, with overrides taking precedence."""
    merged = {}
    for d in args:
        merged.update(d)
    return merged


def limit_ds(ds, egs_limit=None):
    """Limit the dataset to a maximum number of examples."""
    if egs_limit is not None and len(ds) > egs_limit:
        all_rank_print(f"Limiting dataset from {len(ds)} to {egs_limit} examples.")
        ds = ds.take(egs_limit)
    return ds


def to_user_msg(prompt):
    if not isinstance(prompt, str):
        return prompt

    return [{"role": "user", "content": prompt}]


def _extra_info_value(egs, key):
    """Get extra_info value with defaults for required keys."""
    value = egs.get(key)
    if key == "id" and not value:
        audio_ref = egs.get("audio_path") or egs.get("audio_chunk") or egs.get("audio_file") or ""
        value = Path(str(audio_ref)).stem if audio_ref else "unknown_id"
    if key == "language" and not value:
        value = "English"
    if key == "keywords" and value is None:
        value = [""]
    return value


def verl_format_ds(ds, **kwargs):
    """Format the dataset for verl training."""
    prompt_key = kwargs.get("prompt_key", "prompt")
    default_extra_keys = ["id", "language", "keywords"]
    configured_extra_keys = kwargs.get("extra_keys", []) or []
    extra_keys = list(dict.fromkeys(default_extra_keys + list(configured_extra_keys)))

    def map_fn(egs):
        text = egs.get("text", "")
        result = {
            prompt_key: to_user_msg(egs[prompt_key]),
            "reward_model": {"ground_truth": text, "gt_output": egs.get("gt_output", text)},
            "extra_info": {key: _extra_info_value(egs, key) for key in extra_keys},
            "data_source": egs.get("data_source", "asr"),
        }
        return result

    col_names = [x for x in ds.column_names if not x.startswith("audio")]
    map_kwargs = pop_map_kwargs(kwargs)
    map_kwargs["remove_columns"] = list(set(map_kwargs.get("remove_columns", []) + col_names))
    ds = ds.map(map_fn, **map_kwargs, desc="RL formatting")
    return ds


def add_field_ds(ds, **kwargs):
    """Add or overwrite constant fields in the dataset."""
    fields = kwargs.get("fields", {})

    def map_fn(egs):
        return fields

    return ds.map(map_fn, **pop_map_kwargs(kwargs))


def process_ds(ds, **kwargs):
    """Post process the dataset."""
    map_kwargs = pop_map_kwargs(kwargs)
    unsupported = set(kwargs) - {"add_field", "verl_format"}
    if unsupported:
        raise ValueError(f"Unsupported v0 data transforms: {sorted(unsupported)}")
    if add_field_kwargs := kwargs.get("add_field", {}):
        ds = add_field_ds(ds, **merge_kwargs(map_kwargs, add_field_kwargs))
    if verl_format_kwargs := kwargs.get("verl_format", {}):
        ds = verl_format_ds(ds, **merge_kwargs(map_kwargs, verl_format_kwargs))
    return ds


def add_task_info(
    ds, *, style="verb", language=None, lang_hint=False, target_only=False, locale=None, output_locale=None, **kwargs
):
    """Add the prompt, formatted output, and resolved language without changing text."""
    if target_only:
        # Validate the configured targets before resolving per-row languages,
        # including for empty datasets and mixed-language merged audio.
        get_task_prompt(style=style, language=language, lang_hint=lang_hint, target_only=True)

    def add_info(row):
        # A merged list can contain multiple spoken languages. The configured
        # source hint filled missing languages before merging; retain the union
        # here unless an explicit target-language-only prompt is requested.
        merged_list = row.get("random_merge_count") is not None and isinstance(row.get("audio_path"), list)
        hint = row.get("language") if merged_list and not target_only else language
        identifier = hint or row.get("language") or "English"
        lang = resolve_language(identifier)
        return {
            "prompt": get_task_prompt(
                style=style,
                language=lang,
                lang_hint=lang_hint,
                target_only=target_only,
                locale=locale or (identifier if "-" in identifier else None),
            ),
            "gt_output": get_task_output(
                style=style,
                language=lang,
                text=row.get("text", ""),
                components=row.get("components"),
                locale=output_locale,
            ),
            "language": lang,
        }

    return ds.map(add_info, **pop_map_kwargs(kwargs))


def augment(ds, **kwargs):
    """Augment the dataset with additional information."""
    map_kwargs = pop_map_kwargs(kwargs)
    if pre_process_kwargs := kwargs.get("pre_process", {}):
        ds = process_ds(ds, **merge_kwargs(map_kwargs, pre_process_kwargs))
    if add_task_info_kwargs := kwargs.get("add_task_info", {}):
        ds = add_task_info(ds, **merge_kwargs(map_kwargs, add_task_info_kwargs))
    if post_process_kwargs := kwargs.get("post_process", {}):
        ds = process_ds(ds, **merge_kwargs(map_kwargs, post_process_kwargs))
    return ds


def create_audio_dataset(**kwargs):
    """Load the JSONL dependency closure used by Base3a and its validation suites."""
    if kwargs.get("dataset_name") != "jsonl":
        raise ValueError("The Base3a recipe supports dataset_name=jsonl")
    with dist_state().local_main_process_first():
        ds = augment(jsonl_dataset(**kwargs), **kwargs)
    return ds
