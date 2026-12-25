"""D2 的 P5a 选优及九项保留规则；用冻结 R6 实现逐条核验。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from d2_sample import load_rows
from vibevoice_asr.meeting_eval import QwenNormalizer, is_spoken
from vibevoice_asr.moss.format import parse_moss
from vibevoice_asr.moss.rl_score import RewardConfig, der_counts, reference_items
from vibevoice_asr.moss.transcript_parser import parse_transcript


def normalized_rank(values):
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


def p5a(infos):
    """Exactly R6 P5a: average tie ranks of raw frame DER and frozen cp rates."""
    baseline = infos[0]
    keys = ("ref_s", "rank_text_len", "rank_greedy_text_err", "rank_greedy_text_len", "greedy_invalid")
    if any(any(info[key] != baseline[key] for key in keys) for info in infos):
        raise ValueError("Samples disagree on reference or greedy counts")
    result = np.zeros(len(infos), dtype=np.float64)
    valid = [index for index, info in enumerate(infos) if not info["invalid"]]
    if not valid or baseline["greedy_invalid"] or baseline["ref_s"] == 0:
        return result
    length = baseline["rank_text_len"]
    if length <= 0 or baseline["rank_greedy_text_len"] != length:
        raise ValueError("Nonempty P5 reference needs matching positive text lengths")
    greedy_rate = baseline["rank_greedy_text_err"] / length
    if not np.isfinite(greedy_rate) or greedy_rate <= 0:
        raise ValueError("R6 forbids nonempty references with zero/nonfinite greedy text errors")
    negative_der = [
        -sum(infos[index][key] for key in ("miss_s", "fa_s", "conf_s")) / baseline["ref_s"] for index in valid
    ]
    rates = [infos[index]["rank_text_err"] / length for index in valid]
    if not np.all(np.isfinite(negative_der)) or not np.all(np.isfinite(rates)):
        raise ValueError("Nonfinite P5 counts")
    result[valid] = 0.5 * normalized_rank(negative_der) + 0.5 * normalized_rank([-rate for rate in rates])
    return result


def text_counts(row, segments, normalize):
    from meeteval.wer import cpwer

    def seglst(items, crop):
        result = []
        for start, end, speaker, text in items:
            if crop and not 0 <= (start + end) / 2 < row["audio_length"]:
                continue
            words = normalize(text)
            if words:
                result.append(
                    {
                        "session_id": "window",
                        "start_time": start,
                        "end_time": end,
                        "speaker": str(speaker),
                        "words": " ".join(words),
                    }
                )
        return result

    reference = seglst([(s["start"], s["end"], s["speaker"], s["text"]) for s in row["segments"]], True)
    hypothesis = seglst([(s.start, s.end, s.speaker, s.text) for s in segments if is_spoken({"text": s.text})], False)
    length = float(sum(len(segment["words"].split()) for segment in reference))
    if not reference:
        errors = float(sum(len(segment["words"].split()) for segment in hypothesis))
    elif not hypothesis:
        errors = length
    else:
        counts = cpwer(reference, hypothesis)["window"]
        errors, length = float(counts.errors), float(counts.length)
    return {"rank_text_err": errors, "rank_text_len": length}


def candidate_info(row, candidate, normalize):
    """Use the unchanged validity rule from 51c252066 moss.rl_traj.window_validity."""
    parsed = parse_transcript(candidate["raw"])
    reason = "truncated" if candidate["finish_reason"] == "length" else ""
    if not reason and candidate["raw"].strip() and not parsed:
        reason = "unparsed"
    if not reason and any(not 0 <= s.start <= s.end <= row["audio_length"] + 2.0 for s in parsed):
        reason = "bad_time"
    segments = parse_moss(candidate["raw"])
    config = RewardConfig(der_collar=0.0, der_include_overlap=True)
    reference, _ = reference_items(row["segments"], source=row["source"], config=config)
    counts = der_counts(
        reference,
        [(s.start, s.end, s.speaker) for s in segments],
        0,
        row["audio_length"],
        collar=0.0,
        skip_overlap=False,
    )
    return {
        "ref_s": counts["ref"],
        "miss_s": counts["miss"],
        "fa_s": counts["fa"],
        "conf_s": counts["conf"],
        "invalid": int(bool(reason)),
        "invalid_reason": reason,
        **text_counts(row, segments, normalize),
    }


def choose(infos):
    """Choose within n8 first, then compare that same candidate to greedy in the n9 group."""
    if len(infos) != 9:
        raise ValueError("Expected greedy followed by exactly eight samples")
    rewards8 = p5a(infos[1:])
    valid = [i for i in range(8) if not infos[i + 1]["invalid"]]
    if not valid or infos[0]["greedy_invalid"] or infos[0]["ref_s"] == 0:
        return None, False, rewards8.tolist(), p5a(infos).tolist()
    best = max(valid, key=lambda i: rewards8[i]) + 1
    rewards9 = p5a(infos)
    return best, bool(rewards9[best] > rewards9[0]), rewards8.tolist(), rewards9.tolist()


def main(args):
    rows = {row["id"]: row for row in load_rows(args.data)}
    groups = defaultdict(list)
    for shard in range(8):
        for candidate in map(json.loads, (args.samples / f"raw-{shard}.jsonl").read_text().splitlines()):
            groups[candidate["id"]].append(candidate)
    if set(groups) != set(rows):
        raise ValueError("Sampling does not cover exactly the frozen training set")
    normalizers = {
        language: QwenNormalizer(str(args.qwen_eval), language, language == "zh") for language in ("en", "zh")
    }
    args.output.mkdir(parents=True, exist_ok=True)
    stats, retained, audit = Counter(), [], []
    with (args.output / "quality.jsonl").open("w") as quality:
        for identifier, row in rows.items():
            candidates = sorted(groups[identifier], key=lambda c: (c["temperature"], c["candidate"]))
            if [(c["temperature"], c["candidate"]) for c in candidates] != [(0.0, 0), *[(1.0, i) for i in range(8)]]:
                raise ValueError(f"Incomplete/duplicate candidate group: {identifier}")
            normalize = normalizers["en" if row["source"] == "ami_train" else "zh"]
            infos = [candidate_info(row, candidate, normalize) for candidate in candidates]
            greedy = infos[0]
            for info in infos:
                info.update(
                    rank_greedy_text_err=greedy["rank_text_err"],
                    rank_greedy_text_len=greedy["rank_text_len"],
                    greedy_invalid=greedy["invalid"],
                )
            best, keep, reward8, reward9 = choose(infos)
            quality.write(
                json.dumps(
                    {
                        "id": identifier,
                        "infos": infos,
                        "best_index": best,
                        "keep": keep,
                        "P5a_n8": reward8,
                        "P5a_n9": reward9,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["windows"] += 1
            stats["empty_reference"] += int(greedy["ref_s"] == 0)
            stats["greedy_invalid"] += greedy["invalid"]
            if keep:
                selected = infos[best]
                der_good = sum(selected[k] for k in ("miss_s", "fa_s", "conf_s")) < sum(
                    greedy[k] for k in ("miss_s", "fa_s", "conf_s")
                )
                text_good = selected["rank_text_err"] < greedy["rank_text_err"]
                text_worse = selected["rank_text_err"] > greedy["rank_text_err"]
                stats["retained"] += 1
                stats["DER_and_text_strictly_better"] += int(der_good and text_good)
                stats["DER_better_text_worse"] += int(der_good and text_worse)
                retained.append(
                    {**row, "target": candidates[best]["raw"], "selected_candidate": candidates[best]["candidate"]}
                )
            audit.append({"id": identifier, "best_index": best, "keep": keep})
    (args.output / "retained.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in retained))
    summary = {
        **stats,
        "retention_fraction": len(retained) / len(rows),
        "training_allowed": len(retained) >= 400,
        "epoch_steps": (len(retained) + 7) // 8,
        "both_good_fraction_of_retained": stats["DER_and_text_strictly_better"] / len(retained) if retained else None,
        "DER_only_fraction_of_retained": stats["DER_better_text_worse"] / len(retained) if retained else None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--qwen-eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
