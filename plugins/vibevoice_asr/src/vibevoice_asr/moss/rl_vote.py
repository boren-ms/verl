"""Single-window MOSS diarization reward: per-field accuracies voted against the greedy window.

Every field is an accuracy in [0, 1] computed on one window with the model's local
labels, against the row's fine-grained ``segments`` (v2 data format):

* ``word``: 1 - cpWER with the v2 mixed tokenizer (CJK/Thai characters, Latin/digit
  words) for every language; equals ``rl_score.score_span``'s cpWER on English.
* ``char``: 1 - cpCER over letters/digits/marks for every language; equals
  ``score_span``'s cpCER on Chinese.
* ``miss`` / ``fa`` / ``conf``: 1 - (missed / false-alarm / confusion speaker time) /
  reference speaker time, from ``rl_score.der_counts`` (10 ms frames, optimal
  one-to-one speaker map). The default protocol is collar 0 with overlap scored, and
  DER references merged with the v2 ``ref_merge_gap_s_by_source`` rule.
* ``fmt``: 1 when the window output is valid (not truncated, parseable, sane times).

Accuracies are clipped to [0, 1]. An invalid window gets 0 for every field. A window
with no scored reference speech leaves the three DER fields undefined (NaN): they are
excluded from the reduction for both the sample and its greedy baseline, so the window
is reduced over the remaining fields only.

With a greedy baseline, each field is voted by ``recipe.phimm.reward.asr_vote``'s
``compute_measure_vote`` (``delta = acc - acc_greedy``; per-field vote mode, beta,
tol and clip) and the weighted votes are reduced (``reduce: average`` by default).
Without a baseline (the greedy decode itself) the score is 0 and only the accuracies
are returned, so ReMax does not subtract anything again.
"""

from __future__ import annotations

import math
import unicodedata

from .rl_score import RewardConfig, cpwer_counts, der_counts, reference_items, tokens

FIELDS = ("word", "char", "miss", "fa", "conf", "fmt")
DER_FIELDS = ("miss", "fa", "conf")

DEFAULT_FIELDS = {
    "word": {"vote": "delta", "beta": 1.0, "clip": [-2.0, 2.0]},
    "char": {"vote": "delta", "beta": 1.0, "clip": [-2.0, 2.0]},
    "miss": {"vote": "delta", "beta": 1.0, "clip": [-2.0, 2.0]},
    "fa": {"vote": "delta", "beta": 1.0, "clip": [-2.0, 2.0]},
    "conf": {"vote": "delta", "beta": 1.0, "clip": [-2.0, 2.0]},
    "fmt": {"vote": "abs", "beta": 0.05, "clip": [-2.0, 2.0]},
}


def char_tokens(text: str) -> list[str]:
    """Every letter, digit or mark is one token (Chinese characters, English letters)."""
    return [c for c in text.lower() if unicodedata.category(c)[0] in "LNM"]


TOKENIZERS = {"word": tokens, "char": char_tokens}


def _streams(items, lo, hi, tokenize):
    out = {}
    for a, b, spk, text in sorted(items, key=lambda x: (x[0], x[1])):
        if lo <= (a + b) / 2 < hi:
            out.setdefault(spk, []).extend(tokenize(text))
    return out


def _acc(rate: float) -> float:
    return min(max(1.0 - rate, 0.0), 1.0)


def reward_config(cfg: dict | None) -> RewardConfig:
    """DER protocol for the vote reward: collar 0 with overlap unless configured otherwise."""
    cfg = dict(cfg or {})
    cfg.setdefault("der_collar", 0.0)
    cfg.setdefault("der_include_overlap", True)
    cfg.setdefault("ref_merge_gap_s_by_source", {"ami_train": 1.0})
    if cfg.get("protocol", "v2") != "v2":
        raise ValueError("The window vote reward supports the v2 scoring protocol only")
    return RewardConfig(**cfg)


def window_accuracies(row: dict, lo: float, hi: float, segments, *, valid: bool, config: RewardConfig) -> dict:
    """Field accuracies (and raw counts) of one window's local output inside ``[lo, hi)``.

    ``row``: a v2 row (``segments``/``source``); times are relative to its ``offset``.
    ``segments``: hypothesis ``Segment`` objects with local labels and the same time base.
    """
    reference, words = reference_items(row["segments"], source=row["source"], config=config)
    d = der_counts(
        reference,
        [(s.start, s.end, s.speaker) for s in segments],
        lo,
        hi,
        collar=config.der_collar,
        skip_overlap=not config.der_include_overlap,
    )
    hyp = [(s.start, s.end, s.speaker, s.text) for s in segments]
    out = {"ref_s": d["ref"], "miss_s": d["miss"], "fa_s": d["fa"], "conf_s": d["conf"]}
    for name, tokenize in TOKENIZERS.items():
        w = cpwer_counts(_streams(words, lo, hi, tokenize), _streams(hyp, lo, hi, tokenize))
        rate = w["cpwer"] if w["cpwer"] is not None else (0.0 if w["errors"] == 0 else 1.0)
        out[f"{name}_err"], out[f"{name}_len"] = w["errors"], w["length"]
        out[name] = _acc(rate)
    for name in DER_FIELDS:
        out[name] = _acc(d[name] / d["ref"]) if d["ref"] > 0 else math.nan
    out["fmt"] = 1.0 if valid else 0.0
    if not valid:
        for name in FIELDS:
            if not (name in DER_FIELDS and math.isnan(out[name])):
                out[name] = 0.0
    return out


def field_configs(cfg: dict | None) -> dict:
    """Configured fields (defaults when absent); a ``null`` entry drops a default field."""
    if cfg is None:
        return {name: dict(value) for name, value in DEFAULT_FIELDS.items()}
    fields = {}
    for name, value in dict(cfg).items():
        if name not in FIELDS:
            raise ValueError(f"Unsupported window vote field {name!r}; expected one of {FIELDS}")
        if value is None:
            continue
        fields[name] = dict(value)
        if fields[name].get("score", "acc") != "acc":
            raise ValueError("Window vote fields are accuracies (score: acc)")
        fields[name].pop("score", None)
    if not fields:
        raise ValueError("The window vote reward needs at least one field")
    return fields


def vote_reward(accs: dict, baseline: dict | None, *, fields: dict, reduce="average") -> dict:
    """Score one sample's accuracies against its greedy baseline with ``asr_vote`` semantics.

    Returns ``score`` plus, per configured field, ``acc_<f>``, and with a baseline
    ``g_<f>`` (greedy acc), ``d_<f>`` (delta) and ``v_<f>`` (clipped unweighted vote).
    Fields undefined for this window (NaN) are excluded and logged as NaN.
    """
    from recipe.phimm.reward.asr_measure import reduce_scores
    from recipe.phimm.reward.asr_vote import _parse_reduction, compute_measure_vote

    out = {f"acc_{name}": float(accs[name]) for name in fields}
    if not baseline:
        out["score"] = 0.0
        return out
    reduction = _parse_reduction(reduce)
    scores = []
    for name, cfg in fields.items():
        value, base = float(accs[name]), float(baseline[name])
        out[f"g_{name}"] = base
        if math.isnan(value) != math.isnan(base):
            raise ValueError(f"Field {name!r} is defined for only one of sample/greedy on the same window")
        if math.isnan(value):
            out[f"d_{name}"] = out[f"v_{name}"] = math.nan
            continue
        score, delta, vote = compute_measure_vote(name, value, base, cfg)
        scores.append(score)
        out[f"d_{name}"], out[f"v_{name}"] = delta, vote
    out["n_fields"] = len(scores)
    out["score"] = float(reduce_scores(scores, **reduction))
    if not math.isfinite(out["score"]):
        raise ValueError(f"non-finite window vote reward {out}")
    return out
