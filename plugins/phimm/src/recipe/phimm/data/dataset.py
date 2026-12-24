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
"""JSONL loading and transforms required by Base3a training and validation."""

import gzip
import json
import math
import os
import random
import re
import string
from collections.abc import Sequence as SequenceABC
from pathlib import Path

import blobfile as bf
import numpy as np
import pyarrow as pa
import pyarrow.json as pjson
from datasets import Dataset, Features, Sequence, Value, concatenate_datasets
from omegaconf import OmegaConf

from recipe.phimm.data.prompts import get_task_output, get_task_prompt, resolve_language
from recipe.phimm.utils.languages import LANGUAGES
from recipe.phimm.utils.shared import (
    all_rank_print,
    dist_state,
    get_value,
    rank_print,
)
from verl.audio_cache import submit_audio_cache_dataset
from verl.audio_source import (
    AUDIO_AUGMENT_FIELDS,
    audio_spec_source,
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


def clean_tagged_text(ds, **kwargs):
    """Strip angle- or square-bracket tags and move paired contents to keywords."""
    src_field = kwargs.get("src_field", "text")
    tgt_field = kwargs.get("tgt_field", "keywords")
    paired_tag_pattern = re.compile(
        r"<([A-Za-z][\w:.-]*)\b[^>]*>"
        r"((?:(?!<\1\b[^>]*>).)*?)</\1\s*>"
        r"|\[([A-Za-z][\w:.-]*)\]"
        r"((?:(?!\[\3\]).)*?)\[/\3\s*\]",
        re.DOTALL | re.IGNORECASE,
    )
    inline_tag_pattern = re.compile(
        r"\[([A-Za-z][\w:.-]*)(?:\s+|&lt;)"
        r"((?:(?!\[[A-Za-z][\w:.-]*(?:\s+|&lt;)).)*?)\s*\]",
        re.DOTALL | re.IGNORECASE,
    )
    tag_pattern = re.compile(
        r"<[^>]*>"
        r"|\[/?[A-Za-z][\w:.-]*\s*(?:\]|>)"
        r"|\[/?[A-Za-z][\w:.-]*(?:&lt;)?(?=\s)",
        re.IGNORECASE,
    )

    def remove_tags(value):
        value = tag_pattern.sub(" ", value)
        return re.sub(r"\s+", " ", value).strip()

    def clean_tagged_value(value):
        return remove_tags(value or "").strip(string.punctuation + string.whitespace)

    def replace_paired_tag(match):
        value = match.group(2) or match.group(4) or ""
        text = clean_tagged_value(value)
        # Transcribers sometimes put the word separator inside the entity tag,
        # e.g. "from<NE> Morgan Stanley</NE>". Keep it when removing the tag.
        if value and value[0].isspace():
            text = " " + text
        if value and value[-1].isspace():
            text += " "
        return text

    def replace_inline_tag(match):
        return clean_tagged_value(match.group(2))

    def clean_text(egs):
        text = get_value(egs, src_field, "") or ""
        keywords = (
            list(dict.fromkeys(egs.get(tgt_field) or [])) if kwargs.get("preserve_existing_keywords", False) else []
        )
        tagged_values = [
            (match.start(), match.group(2) or match.group(4)) for match in paired_tag_pattern.finditer(text)
        ]
        tagged_values.extend((match.start(), match.group(2)) for match in inline_tag_pattern.finditer(text))
        for _, tagged_value in sorted(tagged_values):
            keyword = clean_tagged_value(tagged_value)
            if keyword and keyword not in keywords:
                keywords.append(keyword)

        text = paired_tag_pattern.sub(replace_paired_tag, text)
        text = inline_tag_pattern.sub(replace_inline_tag, text)
        text = remove_tags(text)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        return {src_field: text, tgt_field: keywords}

    features = ds.features.copy()
    features[tgt_field] = Sequence(Value("string"))
    return ds.map(clean_text, features=features, **pop_map_kwargs(kwargs))


def path_map(ds, **kwargs):
    """Map the dataset paths."""
    field = kwargs.get("field", "audio_path")
    src_part = kwargs.get("src_part", None)
    dst_part = kwargs.get("dst_part", None)

    def map_fn(x):
        x[field] = x[field].replace(src_part, dst_part)
        return x

    if src_part and dst_part:
        ds = ds.map(map_fn, **pop_map_kwargs(kwargs))
    return ds


def cache_audio(ds, **kwargs):
    """Submit remote audio fields for background caching without changing them."""
    fields = kwargs.get("fields", ["audio_path", "audio_chunk"])
    max_workers = int(kwargs.pop("max_workers", 16))
    submit_audio_cache_dataset(ds, fields, max_workers=max_workers)
    return ds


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
    if "reverb" in kwargs:
        from recipe.phimm.utils.audio_reverb import resolve_reverb_settings

        kwargs = resolve_reverb_settings(kwargs)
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


def rename_fields(ds, **kwargs):
    """Map the dataset fields."""
    mappings = kwargs.get("mappings", {})

    def rename_fn(egs):
        output = {}
        for src, dst in mappings.items():
            output[src] = get_value(egs, dst, None)
        return output

    map_kwargs = pop_map_kwargs(kwargs)
    map_kwargs["remove_columns"] = list(set(mappings.values()))
    ds = ds.map(rename_fn, **map_kwargs, desc="Renaming fields")
    return ds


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
    default_extra_keys = ["id", "language", "locale", "task_locale", "keywords"]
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
    # Moving nullable columns into a new struct loses their input schema unless
    # it is declared again. A null-only first writer batch must not freeze later
    # locale strings (or configured nested metadata) to the Arrow null type.
    defaults = {
        **dict.fromkeys(("id", "language", "locale", "task_locale"), Value("string")),
        "keywords": Sequence(Value("string")),
    }
    extra_features = {key: ds.features.get(key, defaults.get(key, Value("null"))) for key in extra_keys}
    for key, default in defaults.items():
        if extra_features[key] == Value("null"):
            extra_features[key] = default
    prompt_feature = ds.features[prompt_key]
    if isinstance(prompt_feature, Value) and prompt_feature.dtype in {"string", "large_string"}:
        prompt_feature = [{"role": Value("string"), "content": prompt_feature}]
    text_feature = ds.features.get("text", Value("string"))
    features = Features({key: value for key, value in ds.features.items() if key not in map_kwargs["remove_columns"]})
    features.update(
        {
            prompt_key: prompt_feature,
            "reward_model": {"ground_truth": text_feature, "gt_output": ds.features.get("gt_output", text_feature)},
            "extra_info": extra_features,
            "data_source": ds.features.get("data_source", Value("string")),
        }
    )
    ds = ds.map(map_fn, features=features, **map_kwargs, desc="RL formatting")
    return ds


def add_field_ds(ds, **kwargs):
    """Add or overwrite constant fields in the dataset."""
    fields = kwargs.get("fields", {})

    def map_fn(egs):
        return fields

    return ds.map(map_fn, **pop_map_kwargs(kwargs))


def _row_audio_duration(row, source):
    """Use exact manifest durations for unmodified sources, otherwise read the source."""
    # Metadata from a parent recording need not describe an audio selector or an
    # augmentation. Preserve the existing source-aware calculation for those.
    if parse_audio_spec(source) is None and "#" not in source and ";" not in source:
        frames, rate = row.get("num_samples"), row.get("sample_rate")
        if frames is not None and rate is not None:
            if any(
                isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v <= 0
                for v in (frames, rate)
            ):
                raise ValueError("random_split duration_guard requires positive finite num_samples/sample_rate")
            return frames / rate
        for field in ("duration", "audio_duration"):
            value = row.get(field)
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError("random_split duration_guard requires a positive finite audio duration")
                return value
    from recipe.phimm.utils.audio import get_audio_duration

    return get_audio_duration(source)


def random_split(
    ds, *, count=(2, 3), seed=42, mode="uniform", jitter=0.2, duration_guard=False, enabled=True, num_proc=None
):
    """Replace audio_path with random percentage ranges during dataset loading.

    By default sample an inclusive uniform count without inspecting duration. All other
    fields stay unchanged. Partitions are fixed by seed and source-row index.
    Uniform cuts preserve the original sampling order. Even-jitter cuts vary
    equally spaced boundaries by at most jitter times the average length.
    With duration_guard, exact manifest frames/rate (then duration/audio_duration)
    avoid rereading remote headers. Missing metadata and selected/augmented sources
    retain the source-aware duration lookup. Durations override count: <8s keeps one
    part, [8,12)s uses two, [12,16)s draws 2-3, and >=16s draws 2-4 uniformly.
    This requires even_jitter with jitter <= 0.2, ensuring >=2.4s split parts.
    """
    if not enabled:
        return ds
    if (
        not isinstance(count, SequenceABC)
        or isinstance(count, str | bytes)
        or len(count) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in count)
        or count[0] > count[1]
    ):
        raise ValueError("random_split count must be [minimum, maximum] with positive ordered integers")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("random_split seed must be an integer")
    if mode not in ("uniform", "even_jitter"):
        raise ValueError("random_split mode must be 'uniform' or 'even_jitter'")
    if mode == "even_jitter" and (
        isinstance(jitter, bool) or not isinstance(jitter, int | float) or not 0 <= jitter < 0.5
    ):
        raise ValueError("random_split jitter must be in [0, 0.5)")
    if not isinstance(duration_guard, bool):
        raise ValueError("random_split duration_guard must be a boolean")
    if duration_guard and (mode != "even_jitter" or jitter > 0.2):
        raise ValueError("random_split duration_guard requires even_jitter with jitter <= 0.2")

    def split(row, index):
        source = row.get("audio_path")
        if not isinstance(source, str) or not source:
            raise ValueError("random_split requires a non-empty scalar audio_path")
        rng = random.Random(seed + index)
        if duration_guard:
            duration = _row_audio_duration(row, source)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("random_split duration_guard requires a positive finite audio duration")
            n = 1 if duration < 8 else rng.randint(2, 2 if duration < 12 else 3 if duration < 16 else 4)
        else:
            n = rng.randint(count[0], count[1])
        if mode == "uniform":
            cuts = sorted(rng.uniform(0, 100) for _ in range(n - 1))
        else:
            step = 100.0 / n
            cuts = [index * step + rng.uniform(-jitter, jitter) * step for index in range(1, n)]
        bounds = [0.0, *cuts, 100.0]
        spec = parse_audio_spec(source)
        selected_source = audio_spec_source(spec) if spec is not None else source
        if ";" in selected_source:
            selected_source += "#0%:100%"
        paths = []
        for start, end in zip(bounds, bounds[1:], strict=False):
            path = f"{selected_source}#{start:.12g}%:{end:.12g}%"
            if spec is not None:
                settings = {k: v for k, v in spec.items() if k not in {"audio_path", "start", "end"}}
                path = json.dumps({"audio_path": path, **settings})
            paths.append(path)
        return {"audio_path": paths}

    # Only materialize the inputs used by the transform. Batch Arrow conversion
    # and writes while keeping every row's RNG seed, calls and output unchanged.
    input_columns = ["audio_path"] + [
        key for key in ("num_samples", "sample_rate", "duration", "audio_duration") if key in ds.column_names
    ]

    def split_batch(*columns_and_indices):
        *columns, indices = columns_and_indices
        rows = (dict(zip(input_columns, values, strict=True)) for values in zip(*columns, strict=True))
        return {"audio_path": [split(row, index)["audio_path"] for row, index in zip(rows, indices, strict=True)]}

    return ds.map(
        split_batch,
        input_columns=input_columns,
        with_indices=True,
        batched=True,
        num_proc=num_proc,
        desc="Random percentage audio splitting",
    )


def voice_code_bench_canonical_ds(ds, **kwargs):
    """Select existing canonical transcript/entity fields without changing audio or SVAD."""

    def select_reference(row):
        return {
            "text": row["canonical"],
            "keywords": [entity["canonical"] for entity in row["entities"]],
            "reference": "canonical",
        }

    return ds.map(select_reference, **pop_map_kwargs(kwargs), desc="Selecting VCB canonical references")


def process_ds(ds, **kwargs):
    """Post process the dataset."""
    map_kwargs = pop_map_kwargs(kwargs)
    unsupported = set(kwargs) - {
        "input_egs_limit",
        "path_map",
        "rename_fields",
        "clean_tagged_text",
        "random_split",
        "audio_augment",
        "cache_audio",
        "add_field",
        "verl_format",
        "voice_code_bench_canonical",
    }
    if unsupported:
        raise ValueError(f"Unsupported Base3a data transforms: {sorted(unsupported)}")
    if input_egs_limit := kwargs.get("input_egs_limit", None):
        ds = limit_ds(ds, egs_limit=input_egs_limit)
    if "voice_code_bench_canonical" in kwargs:
        ds = voice_code_bench_canonical_ds(ds, **merge_kwargs(map_kwargs, kwargs["voice_code_bench_canonical"] or {}))
    if path_map_kwargs := kwargs.get("path_map", {}):
        ds = path_map(ds, **merge_kwargs(map_kwargs, path_map_kwargs))
    if rename_fields_kwargs := kwargs.get("rename_fields", {}):
        ds = rename_fields(ds, **merge_kwargs(map_kwargs, rename_fields_kwargs))
    if "clean_tagged_text" in kwargs:
        clean_tagged_text_kwargs = dict(kwargs.get("clean_tagged_text") or {})
        ds = clean_tagged_text(ds, **merge_kwargs(map_kwargs, clean_tagged_text_kwargs))
    if "random_split" in kwargs:
        split_options = dict(kwargs.get("random_split") or {})
        split_options.setdefault("num_proc", map_kwargs.get("num_proc"))
        ds = random_split(ds, **split_options)
    if "audio_augment" in kwargs:
        audio_augment_kwargs = dict(kwargs.get("audio_augment") or {})
        ds = audio_augment(ds, **merge_kwargs(map_kwargs, audio_augment_kwargs))
    if "cache_audio" in kwargs:
        cache_audio_kwargs = kwargs.get("cache_audio") or {}
        ds = cache_audio(ds, **merge_kwargs(map_kwargs, cache_audio_kwargs))
    if add_field_kwargs := kwargs.get("add_field", {}):
        ds = add_field_ds(ds, **merge_kwargs(map_kwargs, add_field_kwargs))
    if verl_format_kwargs := kwargs.get("verl_format", {}):
        ds = verl_format_ds(ds, **merge_kwargs(map_kwargs, verl_format_kwargs))
    return ds


def mask_foreign_language(ds, *, task_info, **kwargs):
    """Mask foreign speech for verbatim language-hint examples.

    Mixed-language rows require ordered, language-labelled components covering
    the original text; the block never guesses language boundaries.
    """
    if task_info.get("style", "verb") != "verb" or not task_info.get("lang_hint", False):
        return ds
    hint = task_info.get("language")
    if not hint:
        raise ValueError("mask_foreign_language requires an explicit hint language")
    hint = resolve_language(hint)
    if hint.casefold() not in LANGUAGES:
        raise ValueError("mask_foreign_language requires one known hint language")
    marker = kwargs.get("marker", "<foreign_language>")
    if not isinstance(marker, str) or not marker:
        raise ValueError("mask_foreign_language marker must be a nonempty string")

    def single_language(value):
        language = resolve_language(value)
        if language.casefold() not in LANGUAGES:
            raise ValueError("mask_foreign_language requires one known component language")
        return language

    def transform(egs):
        source = egs.get("language")
        if not source or not isinstance(egs.get("text"), str):
            raise ValueError("mask_foreign_language requires source language and transcription")
        components = egs.get("components")
        if components:
            if any(not c.get("language") or not isinstance(c.get("text"), str) for c in components):
                raise ValueError("each language component must have a language and string text")
            languages = [single_language(c["language"]) for c in components]
            original = egs["text"]
            pieces = []
            offset = 0
            for component, language in zip(components, languages, strict=True):
                text = component["text"].strip()
                if not text:
                    continue
                start = original.find(text, offset)
                if start < 0 or original[offset:start].strip():
                    raise ValueError("component text must cover the original transcription in order")
                pieces.append(original[offset:start])
                pieces.append(text if language.casefold() == hint.casefold() else marker)
                offset = start + len(text)
            if original[offset:].strip():
                raise ValueError("component text must cover the original transcription in order")
            pieces.append(original[offset:])
            # A wholly foreign utterance has one target marker even when it has
            # several components. Mixed utterances retain their source spacing.
            if (
                len({lang.casefold() for lang in languages}) == 1
                and languages[0].casefold() != hint.casefold()
                and original.strip()
            ):
                text = marker
            else:
                text = "".join(pieces)
            return {"text": text, "language": hint, "components": None}
        if len(resolve_language(source).split()) != 1:
            raise ValueError("mixed source language requires language-labelled components")
        language = single_language(source)
        return {
            "text": egs["text"] if not egs["text"].strip() or language.casefold() == hint.casefold() else marker,
            "language": hint,
        }

    return ds.map(transform, **pop_map_kwargs(kwargs), desc="Masking foreign-language speech")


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
        identifier = hint or row.get("language") or locale or row.get("locale") or "English"
        lang = resolve_language(identifier)
        resolved_locale = locale or (identifier if "-" in identifier else None)
        return {
            "prompt": get_task_prompt(
                style=style,
                language=lang,
                lang_hint=lang_hint,
                target_only=target_only,
                locale=resolved_locale,
            ),
            "gt_output": get_task_output(
                style=style,
                language=lang,
                text=row.get("text", ""),
                components=row.get("components"),
                locale=output_locale,
            ),
            "language": lang,
            "task_locale": resolved_locale,
        }

    # A writer batch can contain only null locales before a later script hint.
    # Declare nullable strings instead of letting that first batch infer null.
    features = ds.features.copy()
    for field in ("prompt", "gt_output", "language", "task_locale"):
        features[field] = Value("string")
    return ds.map(add_info, features=features, **pop_map_kwargs(kwargs))


def augment(ds, **kwargs):
    """Augment the dataset with additional information."""
    map_kwargs = pop_map_kwargs(kwargs)
    if pre_process_kwargs := kwargs.get("pre_process", {}):
        ds = process_ds(ds, **merge_kwargs(map_kwargs, pre_process_kwargs))
    if "mask_foreign_language" in kwargs:
        mask_kwargs = kwargs.get("mask_foreign_language") or {}
        ds = mask_foreign_language(
            ds, task_info=kwargs.get("add_task_info") or {}, **merge_kwargs(map_kwargs, mask_kwargs)
        )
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
