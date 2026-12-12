"""Long-form rescoring: plain concat, seam dedup (E2), overlap merge (E3), bootstrap, E5.

Operates on ``val_data_gen`` detail rows (``asr_detail`` with ``segment_outputs``,
``asr_segments`` and the parent reference); no decoding.

* ``seam_dedup``: drop the first n (n = 3..1, longest first) words of a segment
  when they repeat the last n words of the previous kept output.
* ``overlap_merge``: merge outputs of overlapping windows. The tail of the
  merged text and the head of the next segment are aligned with an LCS over
  normalized words; the crossover anchor is the matched pair whose position in
  the overlap is nearest the point equidistant from the two segment centres.
* Scoring: ``measure_openasr_en_wer`` (the current evaluator). Outputs record
  ``scorer_provenance``; stored ``n_err`` written by an older scorer (before
  ``de22ea9a`` / ``ab6d6ee9``) will not match and are reported as mismatches.

Source: ``exp/longform-asr`` ``plugins/phimm/src/recipe/phimm/tools/longform_merge.py``
and ``longform_analysis.py`` (commit ``635c6499e``). Changes: corpora and
expected recording counts are arguments, bootstrap is ``analysis.bootstrap``
(same random stream), E5 is ``analysis.cutbin``.

Example::

    python -m recipe.phimm.analysis.longform --out result.json \\
        --run H2='az://.../val_data_gen/{corpus}/1400.jsonl' --run E1='az://.../E1/val_data_gen/{corpus}/0.jsonl' \\
        --overlap-run E3='az://.../E3/val_data_gen/{corpus}/0.jsonl' --baseline H2 --dedup H2 E1 --bins H2 E1
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

_WORD = re.compile(r"[^\w']+")
OPENLONG = {"earnings21": 44, "earnings22": 125, "coraal": 271}


def norm_token(token):
    return _WORD.sub("", token.lower())


def seg_span(segment):
    path = segment["audio_path"] if isinstance(segment, dict) else segment
    start, end = path.rpartition("#")[2].split(":")
    return float(start), float(end)


def clean_segments(segment_outputs, version=2609):
    from recipe.phimm.reward.asr_response import get_hyp_text

    return [get_hyp_text([text], version=version) for text in segment_outputs]


def seam_dedup(texts, max_n=3):
    """Return (texts, removed_word_count) with repeated seam words kept once."""
    out, removed, prev = [], 0, []
    for text in texts:
        words = text.split()
        if prev and words:
            for n in range(min(max_n, len(prev), len(words)), 0, -1):
                a = [norm_token(w) for w in prev[-n:]]
                b = [norm_token(w) for w in words[:n]]
                if all(a) and a == b:
                    words = words[n:]
                    removed += n
                    break
        out.append(" ".join(words))
        if words:
            prev = words
    return out, removed


def lcs_pairs(a, b):
    """Matched index pairs of one longest common subsequence of a and b."""
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i, j] = dp[i + 1, j + 1] + 1 if a[i] and a[i] == b[j] else max(dp[i + 1, j], dp[i, j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] and a[i] == b[j]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif dp[i + 1, j] >= dp[i, j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _merge_pair(acc, prev_span, prev_count, cur, cur_span):
    (ps, pe), (cs, ce) = prev_span, cur_span
    overlap = pe - cs
    if overlap <= 0 or not acc or not cur:
        return acc + cur, {"overlap": overlap, "method": "concat"}
    rate_p = prev_count / max(pe - ps, 1e-6)
    rate_c = len(cur) / max(ce - cs, 1e-6)
    est_p, est_c = rate_p * overlap, rate_c * overlap
    win_p = min(len(acc), int(math.ceil(est_p * 1.5)) + 2)
    win_c = min(len(cur), int(math.ceil(est_c * 1.5)) + 2)
    tail, head = acc[-win_p:], cur[:win_c]
    centre_p, centre_c = (ps + pe) / 2, (cs + ce) / 2
    t_star = min(max((centre_p + centre_c) / 2, cs), pe)
    frac = (t_star - cs) / overlap
    pairs = lcs_pairs([norm_token(w) for w in tail], [norm_token(w) for w in head])
    if pairs:
        pair_set = set(pairs)
        runs = [p for p in pairs if (p[0] - 1, p[1] - 1) in pair_set or (p[0] + 1, p[1] + 1) in pair_set]
        candidates = runs or pairs

        def position(pair):
            i, j = pair
            from_prev = (i - (len(tail) - est_p)) / max(est_p, 1e-6)
            from_cur = j / max(est_c, 1e-6)
            return abs((from_prev + from_cur) / 2 - frac)

        i, j = min(candidates, key=position)
        keep = len(acc) - len(tail) + i
        return acc[:keep] + cur[j:], {
            "overlap": overlap,
            "method": "lcs",
            "matches": len(pairs),
            "dropped_prev": len(acc) - keep,
            "dropped_cur": j,
        }
    drop_p = min(len(acc), int(round(rate_p * (pe - t_star))))
    drop_c = min(len(cur), int(round(rate_c * (t_star - cs))))
    return acc[: len(acc) - drop_p] + cur[drop_c:], {
        "overlap": overlap,
        "method": "time",
        "dropped_prev": drop_p,
        "dropped_cur": drop_c,
    }


def overlap_merge(texts, spans):
    """Merge per-segment texts of overlapping windows into one string."""
    if len(texts) != len(spans):
        raise ValueError("texts and spans must align")
    acc, infos = [], Counter()
    prev_span, prev_count = None, 0
    for text, span in zip(texts, spans, strict=True):
        words = text.split()
        if prev_span is None:
            acc = list(words)
        else:
            acc, info = _merge_pair(acc, prev_span, prev_count, words, span)
            infos[info["method"]] += 1
            infos["dropped_prev"] += info.get("dropped_prev", 0)
            infos["dropped_cur"] += info.get("dropped_cur", 0)
        if words or prev_span is None:
            prev_span, prev_count = span, len(words)
    return " ".join(acc), dict(infos)


def load_rows(path):
    """``{parent: record}`` from one detail JSONL (``asr_detail`` rows)."""
    from recipe.phimm.analysis._io import detail_unit, read_jsonl

    out = {}
    for row in read_jsonl(path):
        parent, source, detail = detail_unit(row)
        if parent in out:
            raise ValueError(f"duplicate parent {parent} in {path}")
        out[parent] = {
            "source": source,
            "reference": detail["reward_model"]["ground_truth"],
            "segment_outputs": detail["segment_outputs"],
            "spans": [seg_span(s) for s in detail["asr_segments"]],
            "n_err": int(row["n_err"]) if "n_err" in row else None,
            "n_ref": int(row["n_ref"]) if "n_ref" in row else None,
        }
    return out


def _score_task(task):
    from recipe.phimm.reward.asr_eval import measure_openasr_en_wer

    key, hyp, reference = task
    m = measure_openasr_en_wer(hyp, reference)
    return key, {k: m[k] for k in ("n_err", "n_ref", "n_ins", "n_del", "n_sub")}


def _bins_task(task):
    from recipe.phimm.analysis.cutbin import bin_recording
    from recipe.phimm.reward.asr_eval import _english_eval_normalizer

    key, reference, segments = task
    return key, bin_recording(reference, segments, _english_eval_normalizer)


def main(argv=None):
    from recipe.phimm.analysis._io import scorer_provenance
    from recipe.phimm.analysis.bootstrap import paired_bootstrap
    from recipe.phimm.analysis.cutbin import table

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], help="NAME=pattern with {corpus}")
    parser.add_argument("--overlap-run", action="append", default=[], help="NAME=pattern; outputs LCS-merged")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--corpora", nargs="+", default=list(OPENLONG))
    parser.add_argument(
        "--expect",
        nargs="*",
        default=None,
        help="CORPUS=N expected recordings (default: OpenLong 44/125/271 when corpora match)",
    )
    parser.add_argument("--dedup", nargs="*", default=[])
    parser.add_argument("--bins", nargs="*", default=[])
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    expected = (
        dict((k, int(v)) for k, v in (e.split("=") for e in args.expect))
        if args.expect is not None
        else (OPENLONG if set(args.corpora) == set(OPENLONG) else {})
    )
    specs = [(*s.split("=", 1), "plain") for s in args.run] + [(*s.split("=", 1), "overlap") for s in args.overlap_run]
    data = {name: {c: load_rows(pattern.format(corpus=c)) for c in args.corpora} for name, pattern, _ in specs}
    base = data[args.baseline]
    audit = {}
    for c in args.corpora:
        parents = set(base[c])
        if c in expected and len(parents) != expected[c]:
            raise SystemExit(f"baseline {c}: {len(parents)} recordings, expected {expected[c]}")
        for name in data:
            if set(data[name][c]) != parents:
                raise SystemExit(f"{name}/{c}: recording set differs from baseline")
            if any(data[name][c][p]["reference"] != base[c][p]["reference"] for p in parents):
                raise SystemExit(f"{name}/{c}: reference text differs from baseline")
        refs = "".join(base[c][p]["reference"] for p in sorted(parents)).encode()
        audit[c] = {"recordings": len(parents), "reference_sha256": hashlib.sha256(refs).hexdigest()}

    variants, extra = {}, {}
    for name, _, kind in specs:
        for c in args.corpora:
            for p, rec in data[name][c].items():
                texts = clean_segments(rec["segment_outputs"])
                if kind == "overlap":
                    merged, info = overlap_merge(texts, rec["spans"])
                    variants.setdefault(f"{name}+merge", {})[(c, p)] = merged
                    variants.setdefault(f"{name}+concat", {})[(c, p)] = " ".join(t for t in texts if t)
                    for k, v in info.items():
                        extra.setdefault(f"{name}+merge", Counter())[k] += v
                else:
                    variants.setdefault(name, {})[(c, p)] = " ".join(t for t in texts if t)
                    if name in args.dedup:
                        deduped, removed = seam_dedup(texts)
                        variants.setdefault(f"{name}+dedup", {})[(c, p)] = " ".join(t for t in deduped if t)
                        extra.setdefault(f"{name}+dedup", Counter())["removed_words"] += removed
    tasks = [((v, c, p), hyp, base[c][p]["reference"]) for v, hyps in variants.items() for (c, p), hyp in hyps.items()]
    with Pool(args.workers) as pool:
        scores = dict(pool.imap_unordered(_score_task, tasks, chunksize=2))

    mismatches = Counter()
    for name, _, kind in specs:
        if kind == "plain":
            for c in args.corpora:
                for p, rec in data[name][c].items():
                    s = scores[(name, c, p)]
                    if rec["n_err"] is not None and (s["n_err"], s["n_ref"]) != (rec["n_err"], rec["n_ref"]):
                        mismatches[name] += 1

    counts = {
        v: {c: {p: (scores[(v, c, p)]["n_err"], scores[(v, c, p)]["n_ref"]) for p in base[c]} for c in args.corpora}
        for v in variants
    }
    results = {}
    for v in variants:
        row = {}
        for c in args.corpora:
            ps = sorted(base[c])
            tot = {k: sum(scores[(v, c, p)][k] for p in ps) for k in ("n_err", "n_ref", "n_ins", "n_del", "n_sub")}
            row[c] = {"wer": tot["n_err"] / tot["n_ref"], **tot}
        row["mean_wer"] = sum(row[c]["wer"] for c in args.corpora) / len(args.corpora)
        if v != args.baseline:
            row["vs_baseline"] = paired_bootstrap(
                counts, [(args.baseline, v)], corpora=args.corpora, reps=args.reps, seed=args.seed
            )
        if v in extra:
            row["variant_info"] = dict(extra[v])
        results[v] = row

    bins = None
    if args.bins:
        tasks = [
            ((c, p), base[c][p]["reference"], {m: clean_segments(data[m][c][p]["segment_outputs"]) for m in args.bins})
            for c in args.corpora
            for p in sorted(base[c])
        ]
        with Pool(args.workers) as pool:
            per = dict(pool.imap_unordered(_bins_task, tasks, chunksize=2))
        bins = []
        for scope in (*args.corpora, "all"):
            bins += table([r for k, r in per.items() if scope == "all" or k[0] == scope], args.bins, scope)

    out = {
        "sources": {n: {"pattern": p, "kind": k} for n, p, k in specs},
        "baseline": args.baseline,
        "audit": audit,
        "rescoring_mismatches_vs_stored": dict(mismatches),
        "results": results,
        "e5_bins": bins,
        "scorer": scorer_provenance(),
        "bootstrap": f"paired by recording within corpus, {args.reps} reps, seed {args.seed}, percentile 95% CI",
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    for v, row in results.items():
        line = f"{v:18s} " + " ".join(f"{c}={100 * row[c]['wer']:.3f}" for c in args.corpora)
        line += f" mean={100 * row['mean_wer']:.3f}"
        if "vs_baseline" in row:
            m = row["vs_baseline"][-1]
            line += f" d={m['delta_pp']:+.3f} [{m['ci95_lo_pp']:+.3f},{m['ci95_hi_pp']:+.3f}]"
        print(line)
    print("mismatches vs stored n_err", dict(mismatches))
    return 0


if __name__ == "__main__":
    sys.exit(main())
