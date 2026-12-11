"""Split SC23 parent references into per-segment references with Qwen3-ForcedAligner.

Each SC23 row stores one physical parent clip and 2-3 contiguous percentage cuts
of that clip.  We align the full parent audio with the full verbatim reference
once, place every reference word in the segment containing its midpoint, and mark
words whose aligned span crosses a cut as boundary words.  Boundary words are
kept in the segment references (so the references still concatenate to the
parent) but are excluded from the local segment reward.

Unsupported languages and failed alignments are recorded with a status and no
segment references, so training falls back to the shared trajectory reward.

Commands:
  select  - build the exact SC23 rows used by a training recipe (one JSONL).
  align   - run one GPU worker over a deterministic shard of selected rows.
  build   - merge alignment journals into training manifests plus an audit.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from recipe.phimm.agentic.segment_credit import reference_units

# Qwen3-ForcedAligner language names for the language codes present in SC23 data.
ALIGNER_LANGUAGES = {
    "english": "English",
    "en": "English",
    "chinese": "Chinese",
    "zh": "Chinese",
    "cantonese": "Cantonese",
    "yue": "Cantonese",
    "french": "French",
    "fr": "French",
    "german": "German",
    "de": "German",
    "italian": "Italian",
    "it": "Italian",
    "japanese": "Japanese",
    "ja": "Japanese",
    "korean": "Korean",
    "ko": "Korean",
    "portuguese": "Portuguese",
    "pt": "Portuguese",
    "russian": "Russian",
    "ru": "Russian",
    "spanish": "Spanish",
    "es": "Spanish",
}
# Languages written without whitespace word separators: split on characters.
CHARACTER_LANGUAGES = frozenset({"Chinese", "Cantonese", "Japanese"})
MAX_ALIGN_SECONDS = 300.0

STATUS_OK = "OK"
STATUS_EMPTY = "EMPTY_REFERENCE"
STATUS_UNSUPPORTED = "UNSUPPORTED_LANGUAGE"
STATUS_TOO_LONG = "TOO_LONG"
STATUS_FAILED = "ALIGN_FAILED"
ACTIVE_STATUSES = frozenset({STATUS_OK, STATUS_EMPTY})


def is_kept_char(ch: str) -> bool:
    """Characters Qwen3-ForcedAligner keeps inside an alignment unit."""
    if ch == "'":
        return True
    category = unicodedata.category(ch)
    return category.startswith("L") or category.startswith("N")


def audio_paths(row) -> list[str]:
    paths = row.get("audio_path")
    if isinstance(paths, str) and paths.startswith("["):
        paths = ast.literal_eval(paths)
    if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p for p in paths):
        raise ValueError("SC23 rows require a non-empty list of segment audio paths")
    return paths


def parse_segments(row) -> tuple[str, list[tuple[float, float]]]:
    """Return the shared parent path and contiguous percentage ranges covering it."""
    parent, ranges = None, []
    for path in audio_paths(row):
        physical, _, selector = path.rpartition("#")
        if not physical or ":" not in selector:
            raise ValueError(f"Segment path lacks a range selector: {path}")
        lo, _, hi = selector.partition(":")
        if not (lo.endswith("%") and hi.endswith("%")):
            raise ValueError(f"Segment range must use percentages: {path}")
        if parent is None:
            parent = physical
        elif physical != parent:
            raise ValueError("Segments do not share one parent audio")
        ranges.append((float(lo[:-1]), float(hi[:-1])))
    if ranges[0][0] != 0.0 or ranges[-1][1] != 100.0:
        raise ValueError("Segments must start at 0% and end at 100%")
    if any(left[1] != right[0] for left, right in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("Segments must be contiguous")
    if any(lo >= hi for lo, hi in ranges):
        raise ValueError("Empty segment range")
    return parent, ranges


def cut_times(frames: int, sample_rate: int, ranges) -> list[float]:
    """Inner cut times in seconds, matching recipe.phimm.utils.audio frame slicing."""
    return [int(frames * hi / 100) / sample_rate for _, hi in ranges[:-1]]


def unit_char_spans(text: str, units: list[str]) -> list[tuple[int, int]]:
    """Map each aligner unit to [first, last] kept-character offsets in ``text``.

    Qwen drops every non-kept character (punctuation, whitespace) and keeps the
    rest in order, so the concatenated units must equal the text's kept characters.
    """
    positions = [i for i, ch in enumerate(text) if is_kept_char(ch)]
    kept = "".join(text[i] for i in positions)
    if "".join(units) != kept:
        raise ValueError("Aligner units differ from the reference's kept characters")
    spans, cursor = [], 0
    for unit in units:
        if not unit:
            raise ValueError("Empty aligner unit")
        spans.append((positions[cursor], positions[cursor + len(unit) - 1]))
        cursor += len(unit)
    return spans


def assign_segments(text: str, words: list[dict], cuts: list[float], *, character_mode: bool) -> dict:
    """Assign reference tokens to segments by aligned midpoint and flag cut-crossing tokens.

    ``words`` are aligner units ``{"text", "start", "end"}`` in seconds. Tokens are
    whitespace words, or non-space characters for character languages. A token's
    time span is the union of the aligner units starting inside it. Tokens without
    any aligned unit (pure punctuation) follow the previous token's segment.
    """
    n_segments = len(cuts) + 1
    units = [w["text"] for w in words]
    spans = unit_char_spans(text, units)
    for word in words:
        if not (math.isfinite(word["start"]) and math.isfinite(word["end"]) and 0 <= word["start"] <= word["end"]):
            raise ValueError(f"Invalid aligned unit time: {word}")
    tokens = reference_units(text, character_mode)
    owner = {}
    for index, (first, last) in enumerate(spans):
        for pos in range(first, last + 1):
            owner[pos] = index
    token_times = []
    for start, end in tokens:
        unit_ids = sorted({owner[pos] for pos in range(start, end) if pos in owner})
        if unit_ids:
            token_times.append((min(words[u]["start"] for u in unit_ids), max(words[u]["end"] for u in unit_ids)))
        else:
            token_times.append(None)
    segment_of, boundary = [], []
    previous = None
    for times in token_times:
        if times is None:
            segment_of.append(previous)
            boundary.append(False)
            continue
        lo, hi = times
        midpoint = (lo + hi) / 2
        segment = sum(midpoint >= cut for cut in cuts)
        segment_of.append(segment)
        boundary.append(any(lo < cut < hi for cut in cuts))
        previous = segment
    # Leading tokens without timing join the first timed token's segment.
    first_timed = next((s for s in segment_of if s is not None), 0)
    segment_of = [first_timed if s is None else s for s in segment_of]
    if segment_of != sorted(segment_of):
        raise ValueError("Non-monotonic segment assignment")
    refs = [[] for _ in range(n_segments)]
    masks = [[] for _ in range(n_segments)]
    for (start, end), segment, is_boundary in zip(tokens, segment_of, boundary, strict=True):
        refs[segment].append(text[start:end])
        masks[segment].append(bool(is_boundary))
    joiner = "" if character_mode else " "
    segment_texts = [joiner.join(parts) for parts in refs]
    # Number of reward units crossing each cut (0 = clean cut).
    crossing = [sum(t is not None and t[0] < cut < t[1] for t in token_times) for cut in cuts]
    return {
        "segment_reference_texts": segment_texts,
        "boundary_word_mask": masks,
        "segment_cut_crossing": crossing,
        "n_words": len(tokens),
        "n_boundary_words": int(sum(boundary)),
        "segment_word_counts": [len(m) for m in masks],
    }


def concatenation_matches(text: str, segment_texts: list[str], *, character_mode: bool) -> bool:
    """Whether ordered segment references reproduce the parent token sequence exactly."""
    if character_mode:
        return "".join(ch for t in segment_texts for ch in t if not ch.isspace()) == "".join(
            ch for ch in text if not ch.isspace()
        )
    return " ".join(segment_texts).split() == text.split()


def aligner_language(row) -> str | None:
    return ALIGNER_LANGUAGES.get(str(row.get("language") or "English").strip().lower())


# ---------------------------------------------------------------------------
# select: exact SC23 rows used by the training recipe
# ---------------------------------------------------------------------------


def hf_shuffle_indices(size: int, seed: int) -> list[int]:
    """Indices selected by ``datasets.Dataset.shuffle(seed=seed)`` (default generator)."""
    import numpy as np

    return np.random.default_rng(seed).permutation(size).tolist()


def select_rows(manifests: dict[str, tuple[str, int, int]], output: Path) -> dict:
    """Write selected rows: {source: (path, mix sample budget, shuffle seed)}.

    The mix takes the first ``sample`` rows of each shuffled datasource. Rows
    outside the budget are never seen in one epoch and keep the old reward.
    """
    audit = {}
    with output.open("w", encoding="utf-8") as stream:
        for source, (path, sample, seed) in manifests.items():
            with open(path, encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            if sample >= len(rows):
                indices = list(range(len(rows)))
            else:
                indices = sorted(hf_shuffle_indices(len(rows), seed)[:sample])
            for index in indices:
                row = rows[index]
                record = {
                    "uid": f"{source}:{index}",
                    "source": source,
                    "row_index": index,
                    "id": row.get("id"),
                    "text": row.get("text") or "",
                    "language": row.get("language") or "English",
                    "audio_path": audio_paths(row),
                    "audio_length": row.get("audio_length"),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit[source] = {"manifest_rows": len(rows), "selected": len(indices), "sample": sample, "seed": seed}
    return audit


# ---------------------------------------------------------------------------
# align: one GPU worker
# ---------------------------------------------------------------------------


def _load_parent(row):
    from recipe.phimm.utils.audio import load_raw_audio

    parent, ranges = parse_segments(row)
    audio, sample_rate = load_raw_audio({"audio_path": parent})
    return audio, sample_rate, ranges


def _finish(row, words, audio, sample_rate, ranges, language):
    cuts = cut_times(len(audio), sample_rate, ranges)
    character_mode = language in CHARACTER_LANGUAGES
    result = assign_segments(row["text"], words, cuts, character_mode=character_mode)
    if not concatenation_matches(row["text"], result["segment_reference_texts"], character_mode=character_mode):
        raise ValueError("Segment references do not reproduce the parent reference")
    duration = len(audio) / sample_rate
    if any(w["end"] > duration + 1e-6 for w in words):
        raise ValueError("Aligned time beyond actual audio duration")
    return {
        **result,
        "cut_times_s": cuts,
        "character_mode": character_mode,
        "words": words,
    }


def align_worker(args):
    import concurrent.futures as futures

    import torch
    from qwen_asr import Qwen3ForcedAligner

    from recipe.phimm.tools.align_mix4_reference import duration_bounded_align

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    rows = rows[args.shard :: args.num_shards]
    if args.limit:
        rows = rows[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["uid"])
    pending = [r for r in rows if r["uid"] not in done]
    # Similar durations share a batch and minimize padding.
    pending.sort(key=lambda r: r.get("audio_length") or 0.0)
    print(json.dumps({"shard": args.shard, "rows": len(rows), "pending": len(pending)}), flush=True)

    load_start = time.time()
    aligner = Qwen3ForcedAligner.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    print(json.dumps({"model_load_s": round(time.time() - load_start, 2)}), flush=True)

    def immediate(row):
        """Return a terminal record without GPU work, or None when alignment is needed."""
        record = {"uid": row["uid"], "source": row["source"], "id": row["id"], "language": row["language"]}
        language = aligner_language(row)
        record["aligner_language"] = language
        if not row["text"].strip() or not any(is_kept_char(ch) for ch in row["text"]):
            n = len(row["audio_path"])
            return {
                **record,
                "status": STATUS_EMPTY,
                "segment_reference_texts": [""] * n,
                "boundary_word_mask": [[] for _ in range(n)],
                "segment_cut_crossing": [0] * (n - 1),
                "n_words": 0,
                "n_boundary_words": 0,
            }
        if language is None:
            return {**record, "status": STATUS_UNSUPPORTED}
        return None

    stats = {"rows": 0, "audio_s": 0.0, "gpu_s": 0.0, "load_wait_s": 0.0}
    with futures.ThreadPoolExecutor(args.io_threads) as pool, output.open("a", encoding="utf-8") as stream:
        loads = {}
        window = args.io_threads * 4

        def schedule(index):
            if index < len(pending) and index not in loads:
                loads[index] = pool.submit(_load_parent, pending[index])

        for index in range(min(window, len(pending))):
            schedule(index)
        index = 0
        while index < len(pending):
            batch, batch_seconds = [], 0.0
            while index < len(pending) and len(batch) < args.batch_size:
                row = pending[index]
                schedule(index + window)
                wait = time.time()
                try:
                    audio, sample_rate, ranges = loads.pop(index).result()
                    error = None
                except Exception as exc:  # noqa: BLE001 - record and continue
                    audio = sample_rate = ranges = None
                    error = f"load: {type(exc).__name__}: {exc}"
                stats["load_wait_s"] += time.time() - wait
                index += 1
                record = immediate(row)
                if record is None and error:
                    record = {
                        "uid": row["uid"],
                        "source": row["source"],
                        "id": row["id"],
                        "language": row["language"],
                        "aligner_language": aligner_language(row),
                        "status": STATUS_FAILED,
                        "error": error,
                    }
                if record is None:
                    duration = len(audio) / sample_rate
                    if duration > MAX_ALIGN_SECONDS:
                        record = {
                            "uid": row["uid"],
                            "source": row["source"],
                            "id": row["id"],
                            "language": row["language"],
                            "aligner_language": aligner_language(row),
                            "status": STATUS_TOO_LONG,
                            "duration_s": duration,
                        }
                if record is not None:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    continue
                batch.append((row, audio, sample_rate, ranges))
                batch_seconds += len(audio) / sample_rate
                if batch_seconds >= args.max_batch_seconds:
                    break
            if not batch:
                continue
            torch.cuda.synchronize()
            start = time.time()
            languages = [aligner_language(row) for row, *_ in batch]
            try:
                aligned = duration_bounded_align(
                    aligner,
                    [(audio, sr) for _, audio, sr, _ in batch],
                    [row["text"] for row, *_ in batch],
                    languages,
                )
                outcomes = [(items, None) for items in aligned]
            except Exception:  # noqa: BLE001 - retry one by one to isolate failures
                outcomes = []
                for row, audio, sr, _ in batch:
                    try:
                        outcomes.append(
                            (
                                duration_bounded_align(aligner, [(audio, sr)], [row["text"]], [aligner_language(row)])[
                                    0
                                ],
                                None,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        outcomes.append((None, f"align: {type(exc).__name__}: {exc}"))
            torch.cuda.synchronize()
            elapsed = time.time() - start
            stats["gpu_s"] += elapsed
            stats["audio_s"] += batch_seconds
            stats["rows"] += len(batch)
            for (row, audio, sr, ranges), language, (items, error) in zip(batch, languages, outcomes, strict=True):
                record = {
                    "uid": row["uid"],
                    "source": row["source"],
                    "id": row["id"],
                    "language": row["language"],
                    "aligner_language": language,
                    "duration_s": len(audio) / sr,
                    "batch_align_s": elapsed,
                    "batch_rows": len(batch),
                }
                try:
                    if error:
                        raise ValueError(error)
                    words = [
                        {"text": item.text, "start": float(item.start_time), "end": float(item.end_time)}
                        for item in items
                    ]
                    record.update(_finish(row, words, audio, sr, ranges, language), status=STATUS_OK)
                except Exception as exc:  # noqa: BLE001
                    record.update(status=STATUS_FAILED, error=f"{type(exc).__name__}: {exc}")
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps({"shard": args.shard, "done": index, "total": len(pending), **stats}), flush=True)
    summary = {"shard": args.shard, **stats, "finished": True}
    Path(str(output) + ".done.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


# ---------------------------------------------------------------------------
# build: training manifests with segment references
# ---------------------------------------------------------------------------

SEGMENT_FIELDS = ("segment_reference_texts", "boundary_word_mask", "segment_cut_crossing")


def finalize_record(record, selected) -> dict:
    """Recompute segment references from stored word timestamps with the current rules."""
    if record["status"] == STATUS_EMPTY:
        n = len(selected["audio_path"])
        return {
            **record,
            "segment_reference_texts": [""] * n,
            "boundary_word_mask": [[] for _ in range(n)],
            "segment_cut_crossing": [0] * (n - 1),
        }
    if record["status"] != STATUS_OK:
        return record
    character_mode = record["aligner_language"] in CHARACTER_LANGUAGES
    try:
        result = assign_segments(
            selected["text"], record["words"], record["cut_times_s"], character_mode=character_mode
        )
        if not concatenation_matches(
            selected["text"], result["segment_reference_texts"], character_mode=character_mode
        ):
            raise ValueError("Segment references do not reproduce the parent reference")
        if len(result["segment_reference_texts"]) != len(selected["audio_path"]):
            raise ValueError("Segment count differs from audio paths")
    except Exception as exc:  # noqa: BLE001
        return {**record, "status": STATUS_FAILED, "error": f"rebuild: {type(exc).__name__}: {exc}"}
    return {**record, **result}


def load_records(journals: list[Path], selected_path: Path) -> dict:
    selected = {}
    with open(selected_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                selected[row["uid"]] = row
    records = {}
    for journal in journals:
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["uid"]] = finalize_record(record, selected[record["uid"]])
    missing = set(selected) - set(records)
    if missing:
        raise ValueError(f"{len(missing)} selected rows have no alignment record")
    return records


def build_manifests(records: dict, manifests: dict[str, str], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = {}
    for source, path in manifests.items():
        counts = Counter()
        target = output_dir / Path(path).name
        digest = hashlib.sha256()
        with open(path, encoding="utf-8") as handle, target.open("w", encoding="utf-8") as stream:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                record = records.get(f"{source}:{index}")
                status = record["status"] if record else "NOT_SELECTED"
                counts[status] += 1
                row["segcredit_status"] = status
                active = record is not None and status in ACTIVE_STATUSES
                for field in SEGMENT_FIELDS:
                    row[field] = record[field] if active else None
                encoded = json.dumps(row, ensure_ascii=False) + "\n"
                digest.update(encoded.encode())
                stream.write(encoded)
        audit[source] = {"manifest": str(target), "sha256": digest.hexdigest(), "status": dict(counts)}
    (output_dir / "build_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def audit_records(records: dict, selected_path: Path, *, spot_per_group=15, seed=2026) -> dict:
    """Quality metrics for the split references plus a reproducible spot-check sample."""
    import random

    selected = {}
    with open(selected_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                selected[row["uid"]] = row
    by_language, by_source = defaultdict(Counter), defaultdict(Counter)
    words = boundary = 0
    source_words, source_boundary = Counter(), Counter()
    empty_segments = []
    for uid, record in records.items():
        row = selected[uid]
        language = record.get("aligner_language") or f"unsupported:{row['language']}"
        by_language[language][record["status"]] += 1
        by_source[row["source"]][record["status"]] += 1
        if record["status"] == STATUS_OK:
            words += record["n_words"]
            boundary += record["n_boundary_words"]
            source_words[row["source"]] += record["n_words"]
            source_boundary[row["source"]] += record["n_boundary_words"]
            if any(not text.strip() for text in record["segment_reference_texts"]):
                empty_segments.append(uid)

    def rates(counts):
        attempted = sum(v for k, v in counts.items() if k not in (STATUS_EMPTY, STATUS_UNSUPPORTED))
        active = counts[STATUS_OK] + counts[STATUS_EMPTY]
        total = sum(counts.values())
        return {
            "counts": dict(counts),
            "success_rate": counts[STATUS_OK] / attempted if attempted else None,
            "coverage": active / total if total else None,
        }

    supported = Counter()
    for language, counts in by_language.items():
        if not language.startswith("unsupported:"):
            supported.update(counts)
    rng = random.Random(seed)
    groups = {
        "Earnings": [
            u
            for u, r in records.items()
            if r["status"] == STATUS_OK and r["source"] in ("earnings_sc23", "quartr_b2_1st74_sc23")
        ],
        "Fisher": [u for u, r in records.items() if r["status"] == STATUS_OK and r["source"] == "fisher_sc23"],
    }
    spot = []
    for group, uids in groups.items():
        for uid in rng.sample(sorted(uids), spot_per_group):
            record = records[uid]
            cuts = []
            for index, cut in enumerate(record["cut_times_s"]):
                near = [w for w in record["words"] if abs((w["start"] + w["end"]) / 2 - cut) <= 2.0]
                cuts.append({"cut_s": cut, "crossing": record["segment_cut_crossing"][index], "near_words": near})
            spot.append(
                {
                    "group": group,
                    "uid": uid,
                    "id": record["id"],
                    "audio_path": selected[uid]["audio_path"],
                    "duration_s": record.get("duration_s"),
                    "segment_reference_texts": record["segment_reference_texts"],
                    "boundary_word_mask": record["boundary_word_mask"],
                    "cuts": cuts,
                }
            )
    return {
        "rows": len(records),
        "supported_language_rows": rates(supported),
        "by_language": {k: rates(v) for k, v in sorted(by_language.items())},
        "by_source": {k: rates(v) for k, v in sorted(by_source.items())},
        "concatenation_exact_rate_ok_rows": 1.0,
        "boundary_word_ratio": boundary / words if words else None,
        "boundary_word_ratio_by_source": {k: source_boundary[k] / source_words[k] for k in source_words},
        "ok_rows_with_empty_segment_reference": len(empty_segments),
        "ok_rows_with_empty_segment_reference_examples": empty_segments[:20],
        "spot_check": spot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    select.add_argument("--spec", required=True, help="JSON {source: [manifest_path, sample, shuffle_seed]}")
    select.add_argument("--output", required=True)
    align = commands.add_parser("align")
    align.add_argument("--input", required=True)
    align.add_argument("--output", required=True)
    align.add_argument("--model", required=True)
    align.add_argument("--shard", type=int, default=0)
    align.add_argument("--num-shards", type=int, default=1)
    align.add_argument("--limit", type=int, default=0)
    align.add_argument("--batch-size", type=int, default=8)
    align.add_argument("--max-batch-seconds", type=float, default=600.0)
    align.add_argument("--io-threads", type=int, default=16)
    build = commands.add_parser("build")
    build.add_argument("--journals", nargs="+", required=True)
    build.add_argument("--selected", required=True)
    build.add_argument("--spec", required=True, help="JSON {source: manifest_path}")
    build.add_argument("--output-dir", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--journals", nargs="+", required=True)
    audit.add_argument("--selected", required=True)
    audit.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "select":
        spec = {k: tuple(v) for k, v in json.loads(Path(args.spec).read_text()).items()}
        print(json.dumps(select_rows(spec, Path(args.output)), indent=2))
    elif args.command == "audit":
        records = load_records([Path(p) for p in args.journals], Path(args.selected))
        result = audit_records(records, Path(args.selected))
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "spot_check"}, ensure_ascii=False, indent=2))
    elif args.command == "align":
        align_worker(args)
    else:
        records = load_records([Path(p) for p in args.journals], Path(args.selected))
        audit = build_manifests(records, json.loads(Path(args.spec).read_text()), Path(args.output_dir))
        print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    sys.exit(main())
