"""Offline long-form analysis: rescoring, seam dedup (E2), overlap merge (E3),
paired recording bootstrap against a baseline, and cut-distance error bins (E5).

Example::

    python -m recipe.phimm.tools.longform_analysis --out result.json \
        --run H2=az://.../val_data_gen/{corpus}/1400.jsonl \
        --run E1=az://.../E1/val_data_gen/{corpus}/0.jsonl \
        --overlap-run E3=az://.../E3/val_data_gen/{corpus}/0.jsonl \
        --baseline H2 --dedup H2 E1 --bins H2 E1
"""

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from multiprocessing import Pool

from recipe.phimm.tools import longform_merge as lm

CORPORA = ("earnings21", "earnings22", "coraal")
EXPECTED = {"earnings21": 44, "earnings22": 125, "coraal": 271}


def _score_task(task):
    key, hyp, reference = task
    m = lm.score(hyp, reference)
    return key, {k: m[k] for k in ("n_err", "n_ref", "n_ins", "n_del", "n_sub")}


def _bins_task(task):
    """E5 for one recording across models sharing the same segmentation."""
    from recipe.phimm.reward.asr_eval import _hf_english_normalizer as normalize

    parent, reference, model_segments = task
    ref = normalize(reference.strip()).split()
    entities = lm.entity_vocabulary(reference, normalize)
    hyps, bounds = {}, {}
    for model, texts in model_segments.items():
        words, starts = [], []
        for text in texts:
            starts.append(len(words))
            words.extend(normalize(text.strip()).split() if text.strip() else [])
        hyps[model], bounds[model] = words, starts[1:]
    maps = {m: lm.hyp_to_ref_map(ref, hyps[m]) for m in hyps}
    n_bounds = {len(b) for b in bounds.values()}
    if len(n_bounds) != 1:
        raise ValueError(f"{parent}: models differ in segmentation")
    cuts, dropped = [], 0
    for k in range(n_bounds.pop()):
        anchors = [maps[m][bounds[m][k]] for m in hyps]
        if max(anchors) - min(anchors) > 2:
            dropped += 1
            continue
        cuts.append(int(statistics.median(anchors)))
    cuts = sorted(cuts)
    words = Counter()
    for r, w in enumerate(ref):
        words[(lm.bin_of(lm.cut_distance(r, cuts)), lm.word_class(w, entities))] += 1
    errors = {}
    for model, hyp in hyps.items():
        c = Counter()
        for op, anchor, word in lm.error_events(ref, hyp):
            c[(lm.bin_of(lm.cut_distance(anchor, cuts)), lm.word_class(word, entities), op)] += 1
        errors[model] = c
    return parent, {"cuts": len(cuts), "cuts_dropped": dropped, "words": words, "errors": errors}


def load(pattern):
    return {c: lm.load_rows([pattern.format(corpus=c)]) for c in CORPORA}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", default=[], help="NAME=pattern with {corpus}")
    parser.add_argument("--overlap-run", action="append", default=[], help="NAME=pattern; outputs LCS-merged")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--dedup", nargs="*", default=[])
    parser.add_argument("--bins", nargs="*", default=[])
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    specs = [(*s.split("=", 1), "plain") for s in args.run] + [(*s.split("=", 1), "overlap") for s in args.overlap_run]
    data, sources = {}, {}
    for name, pattern, kind in specs:
        data[name] = load(pattern)
        sources[name] = {"pattern": pattern, "kind": kind}
    base = data[args.baseline]
    audit = {}
    for c in CORPORA:
        parents = set(base[c])
        if len(parents) != EXPECTED[c]:
            raise SystemExit(f"baseline {c}: {len(parents)} recordings, expected {EXPECTED[c]}")
        for name in data:
            if set(data[name][c]) != parents:
                raise SystemExit(f"{name}/{c}: recording set differs from baseline")
            for p in parents:
                if data[name][c][p]["reference"] != base[c][p]["reference"]:
                    raise SystemExit(f"{name}/{c}: reference differs for {p}")
        refs = "".join(base[c][p]["reference"] for p in sorted(parents)).encode()
        audit[c] = {"recordings": len(parents), "reference_sha256": hashlib.sha256(refs).hexdigest()}

    # Build hypotheses for each variant.
    variants, extra = {}, {}
    for name, _, kind in specs:
        for c in CORPORA:
            for p, rec in data[name][c].items():
                texts = lm.clean_segments(rec["segment_outputs"])
                if kind == "overlap":
                    merged, info = lm.overlap_merge(texts, rec["spans"])
                    variants.setdefault(f"{name}+merge", {})[(c, p)] = merged
                    variants.setdefault(f"{name}+concat", {})[(c, p)] = " ".join(t for t in texts if t)
                    for k, v in info.items():
                        extra.setdefault(f"{name}+merge", Counter())[k] += v
                else:
                    variants.setdefault(name, {})[(c, p)] = " ".join(t for t in texts if t)
                    if name in args.dedup:
                        deduped, removed = lm.seam_dedup(texts)
                        variants.setdefault(f"{name}+dedup", {})[(c, p)] = " ".join(t for t in deduped if t)
                        extra.setdefault(f"{name}+dedup", Counter())["removed_words"] += removed
    tasks = [((v, c, p), hyp, base[c][p]["reference"]) for v, hyps in variants.items() for (c, p), hyp in hyps.items()]
    with Pool(args.workers) as pool:
        scores = dict(pool.imap_unordered(_score_task, tasks, chunksize=2))

    # Exactness check: plain rescoring must reproduce the stored counts.
    mismatches = Counter()
    for name, _, kind in specs:
        if kind != "plain":
            continue
        for c in CORPORA:
            for p, rec in data[name][c].items():
                s = scores[(name, c, p)]
                if (s["n_err"], s["n_ref"]) != (rec["n_err"], rec["n_ref"]):
                    mismatches[name] += 1

    results = {}
    for v in variants:
        row = {}
        for c in CORPORA:
            parents = sorted(base[c])
            e = [scores[(v, c, p)]["n_err"] for p in parents]
            r = [scores[(v, c, p)]["n_ref"] for p in parents]
            row[c] = {"wer": sum(e) / sum(r), "n_err": sum(e), "n_ref": sum(r),
                      **{k: sum(scores[(v, c, p)][k] for p in parents) for k in ("n_ins", "n_del", "n_sub")}}
        row["mean_wer"] = sum(row[c]["wer"] for c in CORPORA) / len(CORPORA)
        if v != args.baseline:
            by = {}
            for c in CORPORA:
                parents = sorted(base[c])
                by[c] = ([scores[(v, c, p)]["n_err"] for p in parents],
                         [scores[(args.baseline, c, p)]["n_err"] for p in parents],
                         [scores[(args.baseline, c, p)]["n_ref"] for p in parents])
            row["vs_baseline"] = lm.paired_bootstrap(by, reps=args.reps, seed=0)
        if v in extra:
            row["variant_info"] = dict(extra[v])
        results[v] = row

    bins = None
    if args.bins:
        tasks = []
        for c in CORPORA:
            for p in sorted(base[c]):
                segs = {m: lm.clean_segments(data[m][c][p]["segment_outputs"]) for m in args.bins}
                tasks.append(((c, p), base[c][p]["reference"], segs))
        with Pool(args.workers) as pool:
            per = dict(pool.imap_unordered(_bins_task, tasks, chunksize=2))
        bins = {"models": args.bins, "corpora": {}}
        for scope in (*CORPORA, "all"):
            keys = [k for k in per if scope == "all" or k[0] == scope]
            words, errs = Counter(), {m: Counter() for m in args.bins}
            for k in keys:
                words.update(per[k]["words"])
                for m in args.bins:
                    errs[m].update(per[k]["errors"][m])
            bins["corpora"][scope] = {
                "cuts": sum(per[k]["cuts"] for k in keys),
                "cuts_dropped_spread_gt2": sum(per[k]["cuts_dropped"] for k in keys),
                "ref_words": [[b, cls, n] for (b, cls), n in sorted(words.items())],
                "errors": {m: [[b, cls, op, n] for (b, cls, op), n in sorted(errs[m].items())] for m in args.bins},
            }

    out = {"sources": sources, "baseline": args.baseline, "audit": audit,
           "rescoring_mismatches_vs_stored": dict(mismatches), "results": results, "e5_bins": bins,
           "scoring": "measure_openasr_en_wer (HF English normalizer, kaldialign merge_compounds=True)",
           "bootstrap": f"paired by recording within corpus, {args.reps} reps, seed 0, percentile 95% CI"}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    for v, row in results.items():
        line = f"{v:18s} " + " ".join(f"{c}={100 * row[c]['wer']:.3f}" for c in CORPORA)
        line += f" mean={100 * row['mean_wer']:.3f}"
        if "vs_baseline" in row:
            vb = row["vs_baseline"]["mean"]
            line += f" d={100 * vb['delta']:+.3f} [{100 * vb['ci95'][0]:+.3f},{100 * vb['ci95'][1]:+.3f}]"
        print(line)
    print("mismatches", dict(mismatches))


if __name__ == "__main__":
    main()
