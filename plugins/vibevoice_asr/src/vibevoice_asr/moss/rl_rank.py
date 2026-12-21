"""P5 group-ranking rewards, leaving the v2 advantage estimator unchanged."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _text_normalizer(qwen_eval_dir: str, language: str):
    from vibevoice_asr.meeting_eval import QwenNormalizer

    language = {"english": "en", "chinese": "zh"}.get(language.lower(), language.lower())
    return QwenNormalizer(qwen_eval_dir, language, char_level=language in ("zh", "ja", "th"))


def ranking_text_counts(row: dict, lo: float, hi: float, segments, qwen_eval_dir: str) -> dict:
    """Use the frozen meeting-eval text protocol, not the differently normalized v2 word/char fields."""
    from meeteval.wer import cpwer

    from vibevoice_asr.meeting_eval import is_spoken

    normalize = _text_normalizer(qwen_eval_dir, row["language"])
    reference = [(item["start"], item["end"], item["speaker"], item["text"]) for item in row["segments"]]
    hypothesis = [
        (segment.start, segment.end, segment.speaker, segment.text)
        for segment in segments
        if is_spoken({"text": segment.text})
    ]

    def seglst(items, crop):
        output = []
        for start, end, speaker, text in items:
            if crop and not lo <= (start + end) / 2 < hi:
                continue
            words = normalize(text)
            if words:
                output.append(
                    {
                        "session_id": "window",
                        "start_time": start,
                        "end_time": end,
                        "speaker": str(speaker),
                        "words": " ".join(words),
                    }
                )
        return output

    reference, hypothesis = seglst(reference, True), seglst(hypothesis, False)
    if not reference:
        return {
            "rank_text_err": float(sum(len(segment["words"].split()) for segment in hypothesis)),
            "rank_text_len": 0.0,
        }
    if not hypothesis:
        length = float(sum(len(segment["words"].split()) for segment in reference))
        return {"rank_text_err": length, "rank_text_len": length}
    counts = cpwer(reference, hypothesis)["window"]
    return {"rank_text_err": float(counts.errors), "rank_text_len": float(counts.length)}


def normalized_rank(values) -> np.ndarray:
    """Map ascending average ranks to [-1, 1], including ties and singleton groups."""
    count = len(values)
    result = np.zeros(count, dtype=np.float64)
    if count < 2:
        return result
    order = sorted(range(count), key=values.__getitem__)
    start = 0
    while start < count:
        end = start + 1
        while end < count and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / (count - 1) - 1
        start = end
    return result


def group_rank_rewards(uids: list[str], infos: list[dict], variant: str) -> np.ndarray:
    """Rank valid samples of each prompt using raw frame DER and unclipped cp text rates.

    Invalid samples and invalid-greedy groups receive zero here; v2 retains responsibility
    for masking them. Empty-reference groups receive equal zero rewards and are skipped.
    A nonempty reference with zero greedy text errors fails closed, as in the P5 precheck.
    """
    if variant not in ("P5a", "P5b"):
        raise ValueError(f"Unknown P5 ranking reward {variant!r}")
    if len(uids) != len(infos):
        raise ValueError("uids and infos must have the same length")
    result = np.zeros(len(uids), dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for index, uid in enumerate(uids):
        groups.setdefault(uid, []).append(index)
    for rows in groups.values():
        baseline = infos[rows[0]]
        baseline_keys = ("ref_s", "rank_text_len", "rank_greedy_text_err", "rank_greedy_text_len", "greedy_invalid")
        if any(any(info[key] != baseline[key] for key in baseline_keys) for info in (infos[index] for index in rows)):
            raise ValueError("Samples of one group disagree on the reference or greedy text counts")
        valid_rows = [index for index in rows if not infos[index]["invalid"]]
        if not valid_rows or baseline["greedy_invalid"] or baseline["ref_s"] == 0:
            continue
        length = baseline["rank_text_len"]
        if length <= 0 or baseline["rank_greedy_text_len"] != length:
            raise ValueError("Nonempty P5 reference needs matching positive text lengths")
        greedy_rate = baseline["rank_greedy_text_err"] / length
        if not np.isfinite(greedy_rate) or greedy_rate <= 0:
            raise ValueError("Nonempty P5 reference needs positive greedy text errors, as in the precheck")
        negative_der = [
            -sum(infos[index][key] for key in ("miss_s", "fa_s", "conf_s")) / baseline["ref_s"] for index in valid_rows
        ]
        rates = [infos[index]["rank_text_err"] / length for index in valid_rows]
        if not np.all(np.isfinite(negative_der)) or not np.all(np.isfinite(rates)):
            raise ValueError("Non-finite P5 scoring counts")
        if variant == "P5a":
            values = 0.5 * normalized_rank(negative_der) + 0.5 * normalized_rank([-rate for rate in rates])
        else:
            keys = [(not bool(rate > 1.01 * greedy_rate), der) for rate, der in zip(rates, negative_der, strict=True)]
            values = normalized_rank(keys)
        result[valid_rows] = values
    return result
