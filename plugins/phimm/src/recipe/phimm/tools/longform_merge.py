"""Offline long-form ASR seam handling, rescoring, paired bootstrap and error bins.

Operates on validation/evaluation detail rows (``asr_detail`` JSON with
``segment_outputs``, ``asr_segments`` and the parent reference); no decoding.

* ``seam_dedup``: drop the first n (n = 3..1, longest first) words of a segment
  when they repeat the last n words of the previous kept output.
* ``overlap_merge``: merge outputs of overlapping windows.  The tail of the
  merged text and the head of the next segment are aligned with an LCS over
  normalized words; the crossover anchor is the matched pair whose word-order
  position in the overlap is nearest the point equidistant from the two
  segment centres.  Conflicting words before it come from the previous
  segment, those after it from the current one.
* Scoring uses ``measure_openasr_en_wer`` (HF English normalizer,
  compound-aware kaldialign), identical to ``openasr_en_eval``.
"""

import json
import math
import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"[^\w']+")


def norm_token(token):
    return _WORD.sub("", token.lower())


def seg_span(segment):
    path = segment["audio_path"] if isinstance(segment, dict) else segment
    start, end = path.rpartition("#")[2].split(":")
    return float(start), float(end)


def clean_segments(segment_outputs, version=2609):
    from recipe.phimm.reward.asr_response import get_hyp_text

    return [get_hyp_text([text], version=version) for text in segment_outputs]


# --------------------------------------------------------------------------- E2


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


# --------------------------------------------------------------------------- E3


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
    """Merge ``cur`` words into ``acc``; return (new_acc, info)."""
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
        runs = [p for k, p in enumerate(pairs) if any(
            q in pairs for q in ((p[0] - 1, p[1] - 1), (p[0] + 1, p[1] + 1)))]
        candidates = runs or pairs

        def position(pair):
            i, j = pair
            from_prev = (i - (len(tail) - est_p)) / max(est_p, 1e-6)
            from_cur = j / max(est_c, 1e-6)
            return abs((from_prev + from_cur) / 2 - frac)

        i, j = min(candidates, key=position)
        keep = len(acc) - len(tail) + i
        return acc[:keep] + cur[j:], {"overlap": overlap, "method": "lcs", "matches": len(pairs),
                                      "dropped_prev": len(acc) - keep, "dropped_cur": j}
    drop_p = min(len(acc), int(round(rate_p * (pe - t_star))))
    drop_c = min(len(cur), int(round(rate_c * (t_star - cs))))
    return acc[: len(acc) - drop_p] + cur[drop_c:], {"overlap": overlap, "method": "time",
                                                    "dropped_prev": drop_p, "dropped_cur": drop_c}


def overlap_merge(texts, spans):
    """Merge per-segment texts of overlapping windows into one word list."""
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


# ------------------------------------------------------------------ loading


def load_rows(paths):
    """Return {parent: record} from detail JSONL files (asr_detail rows)."""
    import blobfile as bf

    out = {}
    for path in paths:
        with bf.BlobFile(path, "r") as stream:
            for line in stream:
                row = json.loads(line)
                detail = json.loads(row["asr_detail"])
                info = detail.get("extra_info") or {}
                parent = info.get("parent_audio_path") or detail["audio_path"].split("#")[0]
                if parent in out:
                    raise ValueError(f"duplicate parent {parent} in {path}")
                out[parent] = {
                    "source": row.get("asr_data_source") or detail.get("data_source"),
                    "id": info.get("id"),
                    "reference": detail["reward_model"]["ground_truth"],
                    "segment_outputs": detail["segment_outputs"],
                    "spans": [seg_span(s) for s in detail["asr_segments"]],
                    "previous_contexts": detail.get("previous_contexts"),
                    "n_err": int(row["n_err"]),
                    "n_ref": int(row["n_ref"]),
                }
    return out


def score(hyp_text, reference):
    from recipe.phimm.reward.asr_eval import measure_openasr_en_wer

    return measure_openasr_en_wer(hyp_text, reference)


# ---------------------------------------------------------------- bootstrap


def corpus_rate(errors, refs):
    return float(np.sum(errors) / np.sum(refs))


def paired_bootstrap(by_corpus, reps=2000, seed=0):
    """by_corpus: {corpus: (err_a[], err_b[], ref[])}; delta = WER(a) - WER(b).

    Recordings are resampled with replacement independently within each corpus;
    the three-corpus mean delta is the equal mean of the per-corpus deltas of
    the same replicate.
    """
    rng = np.random.default_rng(seed)
    result, draws = {}, {}
    for corpus, (ea, eb, ref) in by_corpus.items():
        ea, eb, ref = (np.asarray(x, dtype=np.float64) for x in (ea, eb, ref))
        idx = rng.integers(0, len(ref), size=(reps, len(ref)))
        d = ea[idx].sum(1) / ref[idx].sum(1) - eb[idx].sum(1) / ref[idx].sum(1)
        draws[corpus] = d
        point = corpus_rate(ea, ref) - corpus_rate(eb, ref)
        result[corpus] = {"delta": point, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                          "n_recordings": int(len(ref))}
    mean = np.mean([draws[c] for c in by_corpus], axis=0)
    point = float(np.mean([result[c]["delta"] for c in by_corpus]))
    result["mean"] = {"delta": point, "ci95": [float(np.percentile(mean, 2.5)), float(np.percentile(mean, 97.5))]}
    result["reps"], result["seed"] = reps, seed
    return result


# --------------------------------------------------------------------- E5

BINS = [(0, 1), (2, 3), (4, 7), (8, 15), (16, None)]
_CAP = re.compile(r"[A-Za-z][A-Za-z'&.-]*|[.!?]")


def bin_of(d):
    for lo, hi in BINS:
        if d >= lo and (hi is None or d <= hi):
            return f"{lo}-{hi}" if hi is not None else f">={lo}"
    raise ValueError(d)


def cut_distance(r, cuts):
    """Reference-word distance to the nearest cut; a cut b sits between b-1 and b."""
    import bisect

    if not cuts:
        return 10**9
    i = bisect.bisect_left(cuts, r + 1)
    best = 10**9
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
        if tok.lower() in lower:
            continue
        vocab.update(normalize(tok).split())
    return vocab


def word_class(word, entities):
    if any(ch.isdigit() for ch in word):
        return "number"
    if word in entities:
        return "entity"
    return "other"


def hyp_to_ref_map(ref, hyp):
    """For each hyp index (and len(hyp)), the aligned reference index."""
    from rapidfuzz.distance import Levenshtein

    mapping = [0] * (len(hyp) + 1)
    for tag, a, b, c, d in Levenshtein.opcodes(ref, hyp):
        for k in range(c, d):
            mapping[k] = a + min(k - c, max(b - a - 1, 0)) if tag != "insert" else a
    mapping[len(hyp)] = len(ref)
    return mapping


def error_events(ref, hyp):
    """(op, ref_anchor, word) per error from an ordinary-word alignment."""
    from rapidfuzz.distance import Levenshtein

    events = []
    for tag, a, b, c, d in Levenshtein.opcodes(ref, hyp):
        if tag == "equal":
            continue
        for n in range(max(b - a, d - c)):
            ri = a + n if a + n < b else None
            hi = c + n if c + n < d else None
            if ri is None:
                events.append(("I", min(a, len(ref) - 1), hyp[hi]))
            elif hi is None:
                events.append(("D", ri, ref[ri]))
            else:
                events.append(("S", ri, ref[ri]))
    return events
