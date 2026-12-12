"""D/S/I error breakdown with kaldialign alignments.

* ``dsi_counts``: official counts, ``kaldialign.edit_distance(merge_compounds=True)``
  exactly as ``measure_openasr_en_wer``; D+S+I equals the scorer's ``n_err``.
* ``error_events``: one ``(op, ref_anchor, word)`` per error. The default
  ``aligner="kaldialign"`` uses ``kaldialign.align(merge_compounds=True)``; its
  D/S/I totals equal ``dsi_counts`` (tested). ``aligner="levenshtein"`` is the
  ordinary-word rapidfuzz alignment used by the published E5 / cut-distance
  tables (insertion anchored at the edit block's first reference index,
  clipped to the last word); keep it when reproducing those numbers.
* ``segment_attribution``: per-segment (sub, del, ins, ref) from a whole-parent
  alignment; deletions go to the segment of the previous hypothesis word.

Sources: ``exp/longform-asr`` ``tools/longform_merge.py`` ``error_events``
(``635c6499e``); asr-exp-results ``ctx-mseg-rl/analysis/acl-long-offline-2026-12-11/``
``analyze.py`` ``alignment`` and ``compound.py`` (exact kaldialign 0.12.0
recurrence; replaced here by kaldialign itself); ``exp/openlong-longseg-v4``
``plugins/phimm/scripts/openlong_longseg/analyze_longseg.py`` ``attribute``
(``5035db4c0``).

CLI: rescore detail JSONL and write per-unit and per-corpus D/S/I::

    python -m recipe.phimm.analysis.dsi --input Random='val_data_gen/{corpus}/0.jsonl' \\
        --corpora earnings21 earnings22 coraal --out-dir dsi/
"""

import argparse
import sys
from collections import Counter, defaultdict

from recipe.phimm.analysis._io import read_jsonl, scorer_provenance, write_csv, write_json

EPS = "<eps>"


def dsi_counts(ref, hyp):
    """Official ``{"D", "S", "I", "errors", "n_ref"}`` for normalized word lists."""
    from kaldialign import edit_distance

    if not ref:
        return {"D": 0, "S": 0, "I": 0, "errors": 0, "n_ref": 0}
    result = edit_distance(list(ref), list(hyp), merge_compounds=True)
    return {"D": result["del"], "S": result["sub"], "I": result["ins"], "errors": result["total"], "n_ref": len(ref)}


def _kaldialign_events(ref, hyp):
    from kaldialign import align

    events, r = [], 0
    last = max(len(ref) - 1, 0)
    for a, b in align(list(ref), list(hyp), EPS, merge_compounds=True):
        if a == EPS:
            events.append(("I", min(r, last), b))
            continue
        width = len(a.split(" "))
        if b == EPS:
            events.append(("D", r, a))
        elif a != b and a.replace(" ", "") != b.replace(" ", ""):
            events.append(("S", r, a))
        r += width
    return events


def _levenshtein_events(ref, hyp):
    from rapidfuzz.distance import Levenshtein

    events = []
    for tag, a, b, c, d in Levenshtein.opcodes(list(ref), list(hyp)):
        if tag == "equal":
            continue
        for n in range(max(b - a, d - c)):
            ri = a + n if a + n < b else None
            hi = c + n if c + n < d else None
            if ri is None:
                events.append(("I", min(a, len(ref) - 1), hyp[hi]))
            elif hi is None:
                events.append(("D", ri, ref[ri]))
            elif ref[ri] != hyp[hi]:
                events.append(("S", ri, ref[ri]))
    return events


def error_events(ref, hyp, aligner="kaldialign"):
    """``[(op, ref_anchor, word)]`` with op in D/S/I; insertions carry the hyp word."""
    if aligner == "kaldialign":
        return _kaldialign_events(ref, hyp)
    if aligner == "levenshtein":
        return _levenshtein_events(ref, hyp)
    raise ValueError(f"unknown aligner {aligner!r}")


def segment_attribution(ref, segment_words):
    """Per-segment ``[sub, del, ins, ref]`` from one whole-parent kaldialign alignment."""
    from kaldialign import align

    hyp, owner = [], []
    for index, words in enumerate(segment_words):
        hyp.extend(words)
        owner.extend([index] * len(words))
    counts = [[0, 0, 0, 0] for _ in segment_words]
    if not counts:
        return counts
    current = h = 0
    for r, w in align(list(ref), hyp, EPS):
        if w != EPS:
            current = owner[h]
            h += 1
        if r == EPS:
            counts[current][2] += 1
            continue
        counts[current][3] += 1
        if w == EPS:
            counts[current][1] += 1
        elif r != w:
            counts[current][0] += 1
    return counts


# --------------------------------------------------------------------- CLI


def row_texts(row):
    """``(unit, corpus, reference, hypothesis, segment_texts)`` for a detail row.

    ``val_data_gen``: reference from ``reward_model.ground_truth``; segment
    outputs cleaned with ``get_hyp_text`` (version 2609) as the evaluator does.
    ``result_details``: ``ref`` / ``hyp`` (or ``gts`` / ``clean_output``).
    """
    from recipe.phimm.analysis._io import detail_unit

    unit, corpus, detail = detail_unit(row)
    if "asr_detail" in row:
        from recipe.phimm.reward.asr_response import get_hyp_text

        segments = [get_hyp_text([t], version=2609) for t in detail["segment_outputs"]]
        return unit, corpus, detail["reward_model"]["ground_truth"], " ".join(t for t in segments if t), segments
    for ref_key, hyp_key in (("ref", "hyp"), ("gts", "clean_output")):
        if ref_key in row and hyp_key in row:
            return unit, corpus, row[ref_key], row[hyp_key], None
    raise ValueError(f"row {unit}: no reference/hypothesis fields")


def score_units(rows, normalize=None):
    """Per-unit official D/S/I with a stored-count check."""
    from recipe.phimm.reward.asr_eval import _english_eval_normalizer

    normalize = normalize or _english_eval_normalizer
    out = []
    for row in rows:
        unit, corpus, reference, hypothesis, _ = row_texts(row)
        counts = dsi_counts(normalize(reference.strip()).split(), normalize(hypothesis.strip()).split())
        stored = row.get("n_err")
        out.append(
            {
                "unit": unit,
                "corpus": corpus,
                **counts,
                "stored_n_err": stored,
                "matches_stored": None if stored is None else int(stored) == counts["errors"],
            }
        )
    return out


def summarize(units):
    totals = defaultdict(Counter)
    for u in units:
        totals[u["corpus"]].update({k: u[k] for k in ("D", "S", "I", "errors", "n_ref")})
    rows = []
    for corpus, c in totals.items():
        n = c["n_ref"]
        rows.append(
            {
                "corpus": corpus,
                "n_ref": n,
                "D": c["D"],
                "S": c["S"],
                "I": c["I"],
                "errors": c["errors"],
                "WER": 100 * c["errors"] / n,
                **{f"{k}_per100": 100 * c[k] / n for k in "DSI"},
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", required=True, help="NAME=detail JSONL (may contain {corpus})")
    parser.add_argument("--corpora", nargs="*", default=[])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    summary, all_units = [], []
    for spec in args.input:
        name, pattern = spec.split("=", 1)
        paths = [(c, pattern.format(corpus=c)) for c in args.corpora] if "{corpus}" in pattern else [(None, pattern)]
        units = []
        for corpus, path in paths:
            for u in score_units(read_jsonl(path)):
                u["corpus"] = corpus or u["corpus"]
                units.append({"system": name, **u})
        mismatches = sum(u["matches_stored"] is False for u in units)
        for row in summarize(units):
            summary.append({"system": name, **row})
            print(
                f"{name:16s} {row['corpus']:12s} WER={row['WER']:.3f} D={row['D_per100']:.3f} "
                f"S={row['S_per100']:.3f} I={row['I_per100']:.3f} /100w"
            )
        print(f"{name}: {mismatches} units differ from stored n_err")
        all_units += units
    write_csv(f"{args.out_dir}/dsi_units.csv", all_units)
    write_csv(f"{args.out_dir}/dsi_summary.csv", summary)
    write_json(f"{args.out_dir}/dsi_provenance.json", {"scorer": scorer_provenance(), "inputs": args.input})
    return 0


if __name__ == "__main__":
    sys.exit(main())
