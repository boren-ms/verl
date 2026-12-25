"""E1 金标转换：DER 合并直接调用冻结 scorer，词只按原窗口中点归属一次。"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from vibevoice_asr.moss.format import clean_text, parse_moss
from vibevoice_asr.moss.rl_score import RewardConfig, reference_items

DATA_SHA = "0982b2eb29e546478f4631e5e1e502706f11771e1b5dca8cebc01a6ccfddb955"
CONFIG = RewardConfig(der_collar=0.0, der_include_overlap=True)
MARKER = re.compile(r"&|<[^<>]*>|\[[^\[\]]*\]|[＊*#@_{}|~^=\\]")


def remove_markers(text):
    # AMI的字母拼读下划线也在seed输出中出现，保留；其余标注界符按评分等价清除。
    return re.sub(r"\s+", " ", re.sub(r"&|<[^<>]*>|\[[^\[\]]*\]|[＊*#@{}|~^=\\]", " ", text)).strip()


def convert(row):
    from decimal import ROUND_FLOOR, Decimal

    duration = float(row["audio_length"])
    last_centisecond = float(Decimal(str(duration)).quantize(Decimal("0.01"), rounding=ROUND_FLOOR))
    turns, words = reference_items(row["segments"], source=row["source"], config=CONFIG)
    by_speaker = defaultdict(list)
    for word in words:
        if 0 <= (word[0] + word[1]) / 2 < duration:
            by_speaker[word[2]].append(word)
    visible = []
    empty_turns = []
    used = 0
    for start, end, speaker in turns:
        if end <= 0 or start >= duration:
            continue
        lexical = sorted(
            (word for word in by_speaker[speaker] if start <= word[0] and word[1] <= end),
            key=lambda word: word[:2],
        )
        text = " ".join(remove_markers(word[3]) for word in lexical).strip()
        used += len(lexical)
        begin, stop = max(0.0, start), min(duration, end)
        # 两位小数的结束时间不能因四舍五入越过非整厘秒窗尾。
        if not clean_text(text) or min(round(stop, 2), last_centisecond) <= round(begin, 2):
            empty_turns.append([begin, stop, speaker, text])
            continue
        visible.append((begin, stop, speaker, text))
    if used != sum(map(len, by_speaker.values())):
        raise ValueError(f"Reference words not assigned exactly once: {row['id']}")
    visible.sort(key=lambda item: (item[0], item[1], str(item[2])))
    speakers = {}
    output = []
    for start, end, speaker, text in visible:
        label = speakers.setdefault(speaker, f"S{len(speakers) + 1:02d}")
        leading = " " if row["source"] == "ami_train" else ""
        end = min(round(end, 2), last_centisecond)
        output.append(f"[{start:.2f}][{label}]{leading}{text}[{end:.2f}]")
    target = "".join(output)
    parsed = parse_moss(target)
    if len(parsed) != len(visible):
        raise ValueError(f"MOSS parser lost gold segments: {row['id']}")
    return target, {
        "reference_turns": len(turns),
        "target_turns": len(visible),
        "visible_words": used,
        "speaker_map": speakers,
        "empty_or_subcentisecond_turns": empty_turns,
        "unrounded_turns": [[start, end, speakers[speaker]] for start, end, speaker, _ in visible],
    }


def rttm(session, turns, duration):
    return "".join(
        f"SPEAKER {session} 1 {max(0.0, start):.6f} "
        f"{min(duration, end) - max(0.0, start):.6f} <NA> <NA> {speaker} <NA> <NA>\n"
        for start, end, speaker in turns
        if min(duration, end) > max(0.0, start)
    )


def main(args):
    payload = args.data.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DATA_SHA:
        raise ValueError("Training data differs from frozen v2")
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(rows) != 1768 or len({row["id"] for row in rows}) != 1768:
        raise ValueError("Expected 1768 distinct windows")
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = set(random.Random(0).sample(range(len(rows)), 20))
    references, hypotheses, precise, uem, samples = [], [], [], [], []
    by_source, stats = Counter(), Counter()
    with (args.output / "train.gold.jsonl").open("w") as stream, (args.output / "audit.jsonl").open("w") as audits:
        for index, row in enumerate(rows):
            target, audit = convert(row)
            stream.write(json.dumps({**row, "target": target}, ensure_ascii=False) + "\n")
            by_source[row["source"]] += 1
            stats["empty_targets"] += not bool(target)
            stats["suppressed_turns"] += len(audit["empty_or_subcentisecond_turns"])
            audits.write(
                json.dumps(
                    {"id": row["id"], "source": row["source"], "empty_target": not bool(target), **audit},
                    ensure_ascii=False,
                )
                + "\n"
            )
            if index not in chosen:
                continue
            duration, session = row["audio_length"], row["id"]
            turns, _ = reference_items(row["segments"], source=row["source"], config=CONFIG)
            references.append(rttm(session, turns, duration))
            hypotheses.append(rttm(session, [(s.start, s.end, s.speaker) for s in parse_moss(target)], duration))
            precise.append(rttm(session, audit["unrounded_turns"], duration))
            uem.append(f"{session} 1 0.000000 {duration:.6f}\n")
            samples.append({"index": index, "id": session, "source": row["source"], "target": target, "audit": audit})
    for name, lines in (
        ("reference.rttm", references),
        ("target.rttm", hypotheses),
        ("unrounded.rttm", precise),
        ("reference.uem", uem),
    ):
        (args.output / name).write_text("".join(lines))
    (args.output / "samples20.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    examples = [next(sample for sample in samples if sample["source"] == source) for source in sorted(by_source)]
    (args.output / "examples3.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")
    result = {
        "input_sha256": DATA_SHA,
        "rows": len(rows),
        "by_source": dict(by_source),
        "random_seed": 0,
        "sample_indices": sorted(chosen),
        "epoch_steps": len(rows) // 8,
        **stats,
        "sampled_sources": dict(Counter(sample["source"] for sample in samples)),
    }
    (args.output / "conversion.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
