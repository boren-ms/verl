"""Build teacher pseudo-label JSONL for distillation from batch_infer_score shards.

Each source row is kept when the teacher's greedy hypothesis has WER below
``--max-wer`` against the reference (per-row ``n_err / n_ref`` from the batch
scorer) and its raw response has the canonical single-segment verbatim format.
The kept row is the original manifest row with ``text`` replaced by the teacher's
transcript, so the training data pipeline reproduces the teacher's raw response as
``reward_model.gt_output``. The original reference is retained as
``reference_text``.

Example (repository root, CPU only)::

    python -m recipe.phimm.tools.distill_pseudo_label \
        --shards az://.../pseudo_label/earnings_org \
        --source-jsonl az://.../2611v2s3a_eur_full_verb_v1/earnings_org.jsonl \
        --output-jsonl az://.../pseudo_label/earnings_org_pl_wer10.jsonl \
        --summary-json /tmp/earnings_org_summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

RAW_RE = re.compile(r"\A<src=English><tgt=English>\n<VERBATIM>\n(?P<text>.*)\Z", re.DOTALL)


def _read_lines(path):
    import blobfile as bf

    with bf.BlobFile(path, "r") as stream:
        return [line for line in stream if line.strip()]


def load_shards(directory):
    import blobfile as bf

    directory = directory.rstrip("/")
    # batch_infer_score publishes shards under <output_dir>/generations/.
    if bf.isdir(f"{directory}/generations"):
        directory = f"{directory}/generations"
    names = sorted(name for name in bf.listdir(directory) if name.startswith("part-") and name.endswith(".jsonl"))
    rows = [json.loads(line) for name in names for line in _read_lines(f"{directory}/{name}")]
    rows.sort(key=lambda row: row["sample_id"])
    if [row["sample_id"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"Shards in {directory} are not a complete 0..N-1 sample range")
    return rows


def teacher_text(raw):
    if isinstance(raw, list):
        if len(raw) != 1:
            return None
        raw = raw[0]
    match = RAW_RE.match(raw.strip()) if isinstance(raw, str) else None
    if match is None:
        return None
    text = match.group("text").strip()
    return text or None


def build(results, sources, max_wer):
    """Return (kept manifest rows, summary). ``sources`` are the original manifest rows."""
    from recipe.phimm.data.prompts import get_task_output

    by_id = {}
    for row in sources:
        key = row.get("id")
        if key is None or key in by_id:
            raise ValueError(f"Source manifest needs unique ids; bad id {key!r}")
        by_id[key] = row
    if len(results) != len(sources):
        raise ValueError(f"{len(results)} hypotheses for {len(sources)} source rows")

    reasons = Counter()
    kept, seen = [], set()
    totals = Counter()
    for result in results:
        key = result.get("source_id")
        if key not in by_id or key in seen:
            raise ValueError(f"Hypothesis source_id {key!r} is missing from or repeated in the manifest")
        seen.add(key)
        source = by_id[key]
        duration = float(source.get("audio_length") or result.get("audio_duration") or 0.0)
        scores = result["scores"]
        n_err, n_ref = scores.get("n_err"), scores.get("n_ref")
        totals["rows"] += 1
        totals["seconds"] += duration
        if n_ref:
            totals["n_err"] += n_err
            totals["n_ref"] += n_ref
        if not n_ref:
            reasons["empty_reference"] += 1
            continue
        if n_err / n_ref >= max_wer:
            reasons["wer_at_or_above_threshold"] += 1
            continue
        text = teacher_text(result["raw"])
        raw = result["raw"][0] if isinstance(result["raw"], list) else result["raw"]
        if text is None or get_task_output(style="verb", language="English", text=text) != raw.strip():
            reasons["noncanonical_format"] += 1
            continue
        kept.append({**source, "text": text, "reference_text": source.get("text", ""), "teacher_wer": n_err / n_ref})
        totals["kept_rows"] += 1
        totals["kept_seconds"] += duration
        totals["kept_n_err"] += n_err
        totals["kept_n_ref"] += n_ref
    summary = {
        "max_wer": max_wer,
        "rows": totals["rows"],
        "kept_rows": totals["kept_rows"],
        "kept_row_ratio": totals["kept_rows"] / totals["rows"] if totals["rows"] else 0.0,
        "hours": totals["seconds"] / 3600,
        "kept_hours": totals["kept_seconds"] / 3600,
        "kept_hour_ratio": totals["kept_seconds"] / totals["seconds"] if totals["seconds"] else 0.0,
        "teacher_corpus_wer_all": totals["n_err"] / totals["n_ref"] if totals["n_ref"] else None,
        "teacher_corpus_wer_kept": totals["kept_n_err"] / totals["kept_n_ref"] if totals["kept_n_ref"] else None,
        "dropped": dict(reasons),
    }
    return kept, summary


def main(argv=None):
    import blobfile as bf

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", required=True)
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--max-wer", type=float, default=0.10)
    args = parser.parse_args(argv)
    results = load_shards(args.shards)
    sources = [json.loads(line) for line in _read_lines(args.source_jsonl)]
    kept, summary = build(results, sources, args.max_wer)
    summary.update(shards=args.shards, source_jsonl=args.source_jsonl, output_jsonl=args.output_jsonl)
    if bf.exists(args.output_jsonl):
        raise FileExistsError(f"{args.output_jsonl} exists; write pseudo-labels to a new path")
    with bf.BlobFile(args.output_jsonl, "w") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with bf.BlobFile(args.summary_json, "w") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
