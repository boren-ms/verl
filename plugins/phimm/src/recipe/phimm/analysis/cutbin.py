"""Errors binned by reference-word distance to the nearest segment cut (E5).

A cut ``b`` sits between reference words ``b-1`` and ``b`` (both at distance
0). Each model's segment boundaries are projected to the reference through an
ordinary-word alignment; a cut is kept only when the projections of all
``--cut-models`` agree within ``max_spread`` words (median is used), so every
model is binned against the same cut set. Bins: 0-1, 2-3, 4-7, 8-15, >=16.
Errors are anchored with ``dsi.error_events`` (default ``levenshtein`` as in
the published tables; insertions use the edit block's first reference index).
Word classes: ``number`` (has a digit), ``entity`` (proper-noun proxy from
mid-sentence capitalisation), ``other``.

Sources: ``exp/longform-asr`` ``tools/longform_merge.py`` (``BINS``, ``bin_of``,
``cut_distance``, ``entity_vocabulary``, ``hyp_to_ref_map``) and
``tools/longform_analysis.py`` ``_bins_task`` (``635c6499e``); definitions
identical to asr-exp-results ``ctx-mseg-rl/paper/build_cut_distance.py``.

Positional bins use an ordinary-word alignment and are a diagnostic: do not
add them to compound-aware WER tables.

Example::

    python -m recipe.phimm.analysis.cutbin --run Single='.../val_data_gen/{corpus}/0.jsonl' \\
        --run Random='.../{corpus}/0.jsonl' --corpora earnings21 earnings22 coraal --out-dir e5/
"""

import argparse
import bisect
import re
import statistics
import sys
from collections import Counter, defaultdict

from recipe.phimm.analysis.dsi import error_events

BINS = [(0, 1), (2, 3), (4, 7), (8, 15), (16, None)]
BIN_NAMES = [f"{lo}-{hi}" if hi is not None else f">={lo}" for lo, hi in BINS]
FAR = 10**9
_CAP = re.compile(r"[A-Za-z][A-Za-z'&.-]*|[.!?]")


def bin_of(d):
    for (lo, hi), name in zip(BINS, BIN_NAMES, strict=True):
        if d >= lo and (hi is None or d <= hi):
            return name
    raise ValueError(d)


def cut_distance(r, cuts):
    """Reference-word distance from index ``r`` to the nearest cut (sorted list)."""
    if not cuts:
        return FAR
    i = bisect.bisect_left(cuts, r + 1)
    best = FAR
    if i > 0:
        best = min(best, r - cuts[i - 1])
    if i < len(cuts):
        best = min(best, cuts[i] - 1 - r)
    return best


def entity_vocabulary(reference, normalize):
    """Proper-noun proxy: words capitalised mid-sentence and never lowercase."""
    caps, lower, initial = set(), set(), True
    for tok in _CAP.findall(reference):
        if tok in ".!?":
            initial = True
            continue
        if tok[0].islower():
            lower.add(tok.lower())
        elif not initial and tok not in ("I", "I'm", "I've", "I'll", "I'd", "OK", "Okay"):
            caps.add(tok)
        initial = False
    vocab = set()
    for tok in caps:
        if tok.lower() not in lower:
            vocab.update(normalize(tok).split())
    return vocab


def word_class(word, entities):
    if any(ch.isdigit() for ch in word):
        return "number"
    if word in entities:
        return "entity"
    return "other"


def hyp_to_ref_map(ref, hyp):
    """For each hyp index (and ``len(hyp)``), the aligned reference index."""
    from rapidfuzz.distance import Levenshtein

    mapping = [0] * (len(hyp) + 1)
    for tag, a, b, c, d in Levenshtein.opcodes(ref, hyp):
        for k in range(c, d):
            mapping[k] = a + min(k - c, max(b - a - 1, 0)) if tag != "insert" else a
    mapping[len(hyp)] = len(ref)
    return mapping


def consensus_cuts(ref, model_segments, normalize, max_spread=2):
    """Project each model's segment boundaries; keep cuts whose spread <= ``max_spread``.

    ``model_segments``: ``{model: [segment text, ...]}`` sharing one segmentation.
    Returns ``(sorted cuts, dropped count, {model: normalized hyp words})``.
    """
    hyps, bounds = {}, {}
    for model, texts in model_segments.items():
        words, starts = [], []
        for text in texts:
            starts.append(len(words))
            words.extend(normalize(text.strip()).split() if text.strip() else [])
        hyps[model], bounds[model] = words, starts[1:]
    if len({len(b) for b in bounds.values()}) != 1:
        raise ValueError("models differ in segmentation")
    maps = {m: hyp_to_ref_map(ref, hyps[m]) for m in hyps}
    cuts, dropped = [], 0
    for k in range(len(next(iter(bounds.values())))):
        anchors = [maps[m][bounds[m][k]] for m in hyps]
        if max(anchors) - min(anchors) > max_spread:
            dropped += 1
            continue
        cuts.append(int(statistics.median(anchors)))
    return sorted(cuts), dropped, hyps


def bin_recording(reference, model_segments, normalize, *, cut_models=None, aligner="levenshtein", max_spread=2):
    """E5 counts for one recording: reference words and errors per (bin, class[, op])."""
    ref = normalize(reference.strip()).split()
    entities = entity_vocabulary(reference, normalize)
    chosen = {m: model_segments[m] for m in (cut_models or model_segments)}
    cuts, dropped, _ = consensus_cuts(ref, chosen, normalize, max_spread)
    words = Counter((bin_of(cut_distance(r, cuts)), word_class(w, entities)) for r, w in enumerate(ref))
    errors = {}
    for model, texts in model_segments.items():
        # Segments are normalized separately and concatenated, as for the cut projection.
        hyp = [w for t in texts if t.strip() for w in normalize(t.strip()).split()]
        c = Counter()
        for op, anchor, word in error_events(ref, hyp, aligner):
            c[(bin_of(cut_distance(anchor, cuts)), word_class(word, entities), op)] += 1
        errors[model] = c
    return {"cuts": len(cuts), "cuts_dropped": dropped, "words": words, "errors": errors}


def table(per_recording, models, scope):
    """Flatten summed recording counts to rows (bin x model, all classes) for ``scope``."""
    words, errs = Counter(), {m: Counter() for m in models}
    for rec in per_recording:
        words.update(rec["words"])
        for m in models:
            errs[m].update(rec["errors"][m])
    rows = []
    for name in BIN_NAMES:
        n = sum(v for (b, _), v in words.items() if b == name)
        for m in models:
            ops = Counter()
            for (b, _, op), v in errs[m].items():
                if b == name:
                    ops[op] += v
            e = sum(ops.values())
            rows.append(
                {
                    "scope": scope,
                    "model": m,
                    "distance": name,
                    "N": n,
                    "D": ops["D"],
                    "S": ops["S"],
                    "I": ops["I"],
                    "errors": e,
                    "errors_per100": 100 * e / n if n else None,
                }
            )
    return rows


def main(argv=None):
    from multiprocessing import Pool

    from recipe.phimm.analysis._io import read_jsonl, scorer_provenance, write_csv, write_json
    from recipe.phimm.analysis.dsi import row_texts

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="NAME=val_data_gen JSONL with {corpus}")
    parser.add_argument("--corpora", nargs="+", required=True)
    parser.add_argument("--cut-models", nargs="*", help="models defining consensus cuts (default: all)")
    parser.add_argument("--aligner", choices=("levenshtein", "kaldialign"), default="levenshtein")
    parser.add_argument("--max-spread", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    runs = dict(s.split("=", 1) for s in args.run)
    tasks = []
    for corpus in args.corpora:
        data = {}
        for name, pattern in runs.items():
            data[name] = {}
            for row in read_jsonl(pattern.format(corpus=corpus)):
                unit, _, reference, _, segments = row_texts(row)
                if segments is None:
                    raise SystemExit(f"{name}: cutbin needs val_data_gen rows with segment_outputs")
                data[name][unit] = (reference, segments)
        units = sorted(next(iter(data.values())))
        for name in data:
            if sorted(data[name]) != units:
                raise SystemExit(f"{name}/{corpus}: recording set differs")
        for unit in units:
            refs = {data[n][unit][0] for n in data}
            if len(refs) != 1:
                raise SystemExit(f"{corpus}/{unit}: references differ between runs")
            tasks.append((corpus, unit, refs.pop(), {n: data[n][unit][1] for n in data}))
    with Pool(args.workers) as pool:
        results = pool.map(_task, [(t, args.cut_models, args.aligner, args.max_spread) for t in tasks], chunksize=2)
    by_corpus = defaultdict(list)
    for (corpus, *_), rec in zip(tasks, results, strict=True):
        by_corpus[corpus].append(rec)
        by_corpus["all"].append(rec)
    rows = []
    for scope in (*args.corpora, "all"):
        rows += table(by_corpus[scope], list(runs), scope)
    write_csv(f"{args.out_dir}/cut_distance.csv", rows)
    write_json(
        f"{args.out_dir}/cut_distance_provenance.json",
        {
            "runs": runs,
            "cut_models": args.cut_models or list(runs),
            "aligner": args.aligner,
            "max_spread": args.max_spread,
            "scorer": scorer_provenance(),
            "cuts": {s: sum(r["cuts"] for r in by_corpus[s]) for s in by_corpus},
            "cuts_dropped": {s: sum(r["cuts_dropped"] for r in by_corpus[s]) for s in by_corpus},
        },
    )
    for r in rows:
        if r["scope"] == "all":
            print(f"{r['model']:14s} d={r['distance']:5s} N={r['N']:8d} err/100={r['errors_per100']:.3f}")
    return 0


def _task(packed):
    from recipe.phimm.reward.asr_eval import _english_eval_normalizer

    (corpus, unit, reference, segments), cut_models, aligner, spread = packed
    return bin_recording(
        reference, segments, _english_eval_normalizer, cut_models=cut_models, aligner=aligner, max_spread=spread
    )


if __name__ == "__main__":
    sys.exit(main())
