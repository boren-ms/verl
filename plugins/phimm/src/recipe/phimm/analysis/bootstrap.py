"""Paired, corpus-stratified bootstrap of WER differences with percentile CIs.

Units (recordings, sessions, utterances) are resampled with replacement
independently inside each corpus; every system shares the same resampled
indices, so the difference is paired. Each replicate sums integer errors and
reference words before dividing. ``mean`` is the equal-weight mean of the
per-corpus WERs of the same replicate (the "三集均值" in long-form reports);
``pooled`` divides summed errors by summed reference words across corpora.

Sources merged here (identical random streams, so both reproduce exactly):

* ``exp/longform-asr`` ``plugins/phimm/src/recipe/phimm/tools/longform_merge.py``
  ``paired_bootstrap`` (commit ``635c6499e``; 2,000 reps, seed 0).
* asr-exp-results ``ctx-mseg-rl/analysis/acl-long-offline-2026-12-11/analyze.py``
  ``bootstrap`` (20,000 reps, ``default_rng(394)``, relative WERR CI).

The generator draws one ``(reps, n_units)`` index matrix per corpus, in the
given corpus order, from a single ``numpy.random.default_rng(seed)``; units are
sorted. Reordering corpora or changing the unit set changes the draws.

Inputs: a counts table (CSV / JSONL with system, corpus, unit, errors, n_ref)
or ``val_data_gen`` / ``result_details`` JSONL that already store ``n_err`` and
``n_ref`` per row (``--run NAME=path/with/{corpus}.jsonl``).

Example::

    python -m recipe.phimm.analysis.bootstrap --run H2='az://.../val_data_gen/{corpus}/1400.jsonl' \\
        --run E1='az://.../E1/val_data_gen/{corpus}/0.jsonl' --corpora earnings21 earnings22 coraal \\
        --baseline H2 --out-csv bootstrap.csv --out-json bootstrap.json
"""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np

from recipe.phimm.analysis._io import detail_unit, open_text, read_jsonl, scorer_provenance, write_csv, write_json

METHOD = (
    "Paired bootstrap stratified by corpus; units resampled with replacement within each corpus; "
    "same indices across systems; summed integer errors / reference words per replicate; "
    "{aggregate} aggregate over corpora; percentile 95% CI; no multiplicity correction."
)


def _arrays(counts, system, corpus, units):
    rows = counts[system][corpus]
    if set(rows) != set(units):
        missing, extra = sorted(set(units) - set(rows))[:3], sorted(set(rows) - set(units))[:3]
        raise ValueError(f"{system}/{corpus}: unit set differs (missing {missing}, extra {extra})")
    errors = np.array([rows[u][0] for u in units], dtype=np.int64)
    refs = np.array([rows[u][1] for u in units], dtype=np.int64)
    return errors, refs


def paired_bootstrap(counts, pairs, *, corpora=None, reps=2000, seed=0, aggregate="mean"):
    """Return one row per (pair, corpus) plus the aggregate row.

    ``counts``: ``{system: {corpus: {unit: (errors, n_ref)}}}``.
    ``pairs``: ``[(baseline, target), ...]``; ``delta = WER(target) - WER(baseline)``
    in percentage points (negative = target better). ``relative_werr`` is
    ``100 * (1 - WER(target) / WER(baseline))``.
    """
    if aggregate not in ("mean", "pooled", "none"):
        raise ValueError(f"unknown aggregate {aggregate!r}")
    systems = list(dict.fromkeys(s for pair in pairs for s in pair))
    for system in systems:
        if system not in counts:
            raise KeyError(f"system {system!r} not in counts ({sorted(counts)})")
    if corpora is None:
        corpora = list(dict.fromkeys(c for s in systems for c in counts[s]))
    rng = np.random.default_rng(seed)
    draws, points, totals = {}, {}, {}
    for corpus in corpora:
        units = sorted(counts[systems[0]][corpus])
        if not units:
            raise ValueError(f"{corpus}: no units")
        index = rng.integers(0, len(units), size=(reps, len(units)))
        reference = None
        for system in systems:
            errors, refs = _arrays(counts, system, corpus, units)
            if reference is None:
                reference = refs
            elif not np.array_equal(refs, reference):
                raise ValueError(f"{system}/{corpus}: reference word counts differ from {systems[0]}; not paired")
            draws[system, corpus] = 100.0 * errors[index].sum(axis=1) / refs[index].sum(axis=1)
            points[system, corpus] = 100.0 * errors.sum() / refs.sum()
            totals[system, corpus] = (errors[index].sum(axis=1), refs[index].sum(axis=1), errors.sum(), refs.sum())
    scopes = list(corpora)
    if aggregate != "none" and len(corpora) > 1:
        scopes.append(aggregate)
        for system in systems:
            if aggregate == "mean":
                draws[system, aggregate] = np.mean([draws[system, c] for c in corpora], axis=0)
                points[system, aggregate] = float(np.mean([points[system, c] for c in corpora]))
            else:
                err = sum(totals[system, c][0] for c in corpora)
                ref = sum(totals[system, c][1] for c in corpora)
                draws[system, aggregate] = 100.0 * err / ref
                points[system, aggregate] = (
                    100.0 * sum(totals[system, c][2] for c in corpora) / sum(totals[system, c][3] for c in corpora)
                )
    rows = []
    for baseline, target in pairs:
        for scope in scopes:
            delta = draws[target, scope] - draws[baseline, scope]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            wlo = whi = None
            if np.all(draws[baseline, scope] > 0):  # relative WERR is undefined when a replicate has WER 0
                werr = 100.0 * (1.0 - draws[target, scope] / draws[baseline, scope])
                wlo, whi = (float(x) for x in np.percentile(werr, [2.5, 97.5]))
            base_wer, target_wer = points[baseline, scope], points[target, scope]
            rows.append(
                {
                    "baseline": baseline,
                    "target": target,
                    "corpus": scope,
                    "n_units": len(counts[baseline][scope]) if scope in corpora else None,
                    "baseline_wer": base_wer,
                    "target_wer": target_wer,
                    "delta_pp": target_wer - base_wer,
                    "ci95_lo_pp": float(lo),
                    "ci95_hi_pp": float(hi),
                    "relative_werr": 100.0 * (1.0 - target_wer / base_wer) if base_wer else None,
                    "werr_ci95_lo": wlo,
                    "werr_ci95_hi": whi,
                    "significant": bool(lo > 0 or hi < 0),
                }
            )
    return rows


# ---------------------------------------------------------------- loading


def counts_from_table(
    path, *, system_col="system", corpus_col="corpus", unit_col="unit", errors_col="errors", nref_col="n_ref"
):
    """Read a counts CSV/JSONL into ``{system: {corpus: {unit: (errors, n_ref)}}}``."""
    if str(path).endswith((".jsonl", ".json")):
        rows = read_jsonl(path)
    else:
        with open_text(path) as stream:
            rows = list(csv.DictReader(stream))
    counts = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        unit = row[unit_col]
        bucket = counts[row[system_col]][row[corpus_col]]
        if unit in bucket:
            raise ValueError(f"duplicate unit {unit} for {row[system_col]}/{row[corpus_col]}")
        bucket[unit] = (int(row[errors_col]), int(row[nref_col]))
    return counts


def counts_from_details(pattern, corpora):
    """``{corpus: {unit: (n_err, n_ref)}}`` from detail JSONL rows with stored counts.

    ``pattern`` may contain ``{corpus}``; without it, one file holds every
    corpus and rows are split by their data source.
    """
    out = defaultdict(dict)
    files = [(c, pattern.format(corpus=c)) for c in corpora] if "{corpus}" in pattern else [(None, pattern)]
    for corpus, path in files:
        for row in read_jsonl(path):
            unit, source, _ = detail_unit(row)
            key = corpus or source
            if corpora and key not in corpora:
                continue
            if "n_err" not in row or "n_ref" not in row:
                raise ValueError(f"{path}: rows lack n_err/n_ref; rescore with recipe.phimm.analysis.longform first")
            if unit in out[key]:
                raise ValueError(f"{path}: duplicate unit {unit}")
            out[key][unit] = (int(row["n_err"]), int(row["n_ref"]))
    return out


def format_rows(rows):
    lines = []
    for r in rows:
        lines.append(
            f"{r['target']} - {r['baseline']} [{r['corpus']}]: {r['delta_pp']:+.3f} pp "
            f"[{r['ci95_lo_pp']:+.3f}, {r['ci95_hi_pp']:+.3f}]  ({r['baseline_wer']:.3f} -> {r['target_wer']:.3f})"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", help="CSV/JSONL with per-unit integer counts")
    parser.add_argument("--system-col", default="system")
    parser.add_argument("--corpus-col", default="corpus")
    parser.add_argument("--unit-col", default="unit")
    parser.add_argument("--errors-col", default="errors")
    parser.add_argument("--nref-col", default="n_ref")
    parser.add_argument("--run", action="append", default=[], help="NAME=detail JSONL path, may contain {corpus}")
    parser.add_argument("--corpora", nargs="+", help="corpus order (fixes the random stream); default: input order")
    parser.add_argument("--baseline", help="compare every other system against this one")
    parser.add_argument("--pair", action="append", default=[], help="BASELINE:TARGET (repeatable)")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aggregate", choices=("mean", "pooled", "none"), default="mean")
    parser.add_argument("--out-csv")
    parser.add_argument("--out-json")
    args = parser.parse_args(argv)

    counts = {}
    if args.counts:
        counts.update(
            counts_from_table(
                args.counts,
                system_col=args.system_col,
                corpus_col=args.corpus_col,
                unit_col=args.unit_col,
                errors_col=args.errors_col,
                nref_col=args.nref_col,
            )
        )
    for spec in args.run:
        name, pattern = spec.split("=", 1)
        if "{corpus}" in pattern and not args.corpora:
            parser.error("--run with {corpus} needs --corpora")
        counts[name] = counts_from_details(pattern, args.corpora)
    if not counts:
        parser.error("give --counts or --run")
    pairs = [tuple(p.split(":", 1)) for p in args.pair]
    if args.baseline:
        pairs += [(args.baseline, s) for s in counts if s != args.baseline]
    if not pairs:
        parser.error("give --baseline or --pair")
    rows = paired_bootstrap(
        counts, pairs, corpora=args.corpora, reps=args.reps, seed=args.seed, aggregate=args.aggregate
    )
    print(format_rows(rows))
    if args.out_csv:
        write_csv(args.out_csv, rows)
    if args.out_json:
        write_json(
            args.out_json,
            {
                "method": METHOD.format(aggregate=args.aggregate),
                "reps": args.reps,
                "seed": args.seed,
                "corpora": args.corpora,
                "numpy": np.__version__,
                "scorer": scorer_provenance() if args.run else "counts taken from --counts table",
                "inputs": {"counts": args.counts, "runs": args.run},
                "rows": rows,
            },
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
