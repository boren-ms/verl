#!/usr/bin/env python3
"""segcf sc4 的等价复现与审计；原 20261203 生成脚本已遗失，本脚本不是原脚本。

固定 seed=20261215；每个 parent/replica 的 SHA256 派生独立 RNG。
K=min(4,floor(duration))，用每段 1 秒加均匀 simplex 余量生成切分。
保留完整父参考，音频不重编码；不足 1 秒的输入默认报错，不能静默丢弃。
--allow-approved-short-clip 仅允许主人批准的指定 0.432 秒 ml1k 条目保留 K=1。
只在远程 CPU 上运行，调用方应设置 nice 并限制 --workers。
"""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = 20261215
APPROVED_SHORT_ID = "cv15_zh_chunk_7d49a442-869e-11ef-95e9-293e8702561b_64"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def save_rows(path, rows):
    # gzip mtime 固定，重复运行时压缩产物的 hash 也可复现。
    with Path(path).open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())


def sources(row):
    value = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
    result = value if isinstance(value, list) else [value]
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise ValueError(f"无效音频引用：{row.get('id')}")
    return result


def original_source(row):
    items = sources(row)
    if len(items) != 1:
        raise ValueError("生成输入必须是未切分的原始条目")
    return items[0].removesuffix("#0%:100%")


def with_duration(row):
    duration = row.get("audio_length")
    if duration is None:
        # 只读音频 header，无需初始化 Ray/Torch 或使用 GPU。
        repo = Path(__file__).resolve().parents[3]
        if "verl" not in sys.modules:
            package = types.ModuleType("verl")
            package.__path__ = [str(repo / "verl")]
            sys.modules["verl"] = package
        from recipe.phimm.utils.audio import get_audio_duration

        items = sources(row)
        if len(items) == 1:
            parent = items[0]
        else:
            parents = {item.rpartition("#")[0] for item in items}
            if len(parents) != 1 or not all("#" in item for item in items):
                raise ValueError("缺少时长且无法从多段 selector 推导唯一父音频")
            parent = parents.pop()
        duration = get_audio_duration(parent)
    if isinstance(duration, bool) or not isinstance(duration, int | float) or not math.isfinite(duration):
        raise ValueError("audio_length 必须是有限正数")
    if duration <= 0:
        raise ValueError("audio_length 必须大于 0")
    return {**row, "audio_length": float(duration)}


def load_durations(rows, workers):
    # 提前初始化依赖，避免多个线程同时设置 verl 模块占位符。
    missing = next((row for row in rows if row.get("audio_length") is None), None)
    if missing is not None:
        with_duration(missing)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(with_duration, rows))


def partition(row, replica, seed, allow_approved_short_clip=False):
    source, duration = original_source(row), row["audio_length"]
    approved_short = (
        allow_approved_short_clip and row.get("id") == APPROVED_SHORT_ID and math.isclose(duration, 0.432, abs_tol=1e-9)
    )
    if duration < 1 and not approved_short:
        raise ValueError(f"原音频不足 1 秒，无法满足最短段规则：{row.get('id')}，{duration}")
    count = max(1, min(4, math.floor(duration)))
    digest = hashlib.sha256(json.dumps([seed, source, replica], ensure_ascii=False).encode()).hexdigest()
    row_seed = int(digest[:16], 16)
    rng = random.Random(row_seed)
    weights = [rng.expovariate(1.0) for _ in range(count)]
    total = sum(weights)
    lengths = [1 + (duration - count) * weight / total for weight in weights]
    bounds = [0.0]
    for length in lengths[:-1]:
        bounds.append(bounds[-1] + length / duration * 100)
    bounds.append(100.0)
    # 与原 loader 相同：外层百分比 selector 作用于完整父音频。
    selected = source + "#0%:100%" if ";" in source else source
    return {
        **row,
        "id": f"{row.get('id', hashlib.sha256(source.encode()).hexdigest())}__sc4__r{replica}",
        "original_id": row.get("id"),
        "original_audio_path": sources(row)[0],
        "audio_path": [f"{selected}#{a:.15g}%:{b:.15g}%" for a, b in zip(bounds, bounds[1:], strict=False)],
        "random_segment_count": count,
        "random_segment_target_count": 4,
        "random_segment_replica": replica,
        "random_segment_seed": row_seed,
        "earnings_variant": "segmented",
        "approved_subsecond_exception": approved_short,
    }


def quantile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def segment_lengths(row):
    duration = row["audio_length"]
    items, parts, previous, parent = sources(row), [], 0.0, None
    for source in items:
        match = re.fullmatch(r"(.*)#([\d.eE+-]+)(%?):([\d.eE+-]*)(%?)", source)
        if match is None:
            if len(items) == 1:
                return [duration]
            raise ValueError(f"不能解析切点：{source}")
        if match[4] and match[3] != match[5]:
            raise ValueError("同一 selector 的起止单位不一致")
        scale = duration / 100 if match[3] else 1
        start = float(match[2]) * scale
        end = float(match[4]) * scale if match[4] else duration
        # 旧清单的秒制 selector 仅保留约六位有效数字，允许 1 ms 舍入。
        if not math.isclose(start, previous, abs_tol=1e-3) or not start < end <= duration + 1e-3:
            raise ValueError("切分不连续或越界")
        if parent is not None and parent != match[1]:
            raise ValueError("切分混入不同父音频")
        parent, previous = match[1], end
        parts.append(end - start)
    if not math.isclose(previous, duration, abs_tol=1e-3):
        raise ValueError("未覆盖完整父音频")
    if row.get("random_segment_count", len(parts)) != len(parts):
        raise ValueError("random_segment_count 与实际 K 不一致")
    return parts


def summarize(rows):
    counts, lengths = Counter(), []
    for row in rows:
        parts = segment_lengths(row)
        counts[len(parts)] += 1
        lengths.extend(parts)
    if not rows:
        raise ValueError("空清单")
    return {
        "rows": len(rows),
        "K_counts": {str(k): counts[k] for k in range(1, 5)},
        "K_percent": {str(k): counts[k] / len(rows) * 100 for k in range(1, 5)},
        "segments": len(lengths),
        "segment_seconds": {"min": min(lengths), **{f"p{p}": quantile(lengths, p / 100) for p in (10, 50, 90)}},
        "segments_below_1s": sum(length < 1 - 1e-8 for length in lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "stats", "compare", "eur", "subset", "durations"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--transformation", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--allow-approved-short-clip", action="store_true", help="仅允许获批的指定 0.432 秒 ml1k 原音频保留 K=1"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers 必须在 1 到 8 之间")
    if args.action in ("generate", "eur", "subset", "durations") and args.report is None:
        parser.error("generate / eur / subset / durations 必须提供 --report")
    rows = read_rows(args.input)
    provenance = {"input": str(args.input), "input_sha256": sha256(args.input), "script_sha256": sha256(__file__)}
    if args.action == "subset":
        if not args.reference:
            parser.error("subset 需要 --reference")
        reference = read_rows(args.reference)
        members = {row["id"]: row for row in reference}
        if len(members) != len(reference) or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("parent id 不唯一")
        output = [row for row in rows if row["id"] in members]
        if len(output) != len(reference):
            raise ValueError("原始音频没有覆盖全部参考 parent")
        for row in output:
            paired = members[row["id"]]
            if row["text"] != paired["text"]:
                raise ValueError("parent 参考文本不一致")
            parent = sources(paired)[0].rpartition("#")[0].removesuffix("#0%:100%")
            if original_source(row) != parent:
                raise ValueError("parent 原始音频不一致")
        save_rows(args.output, output)
        provenance.update(
            membership_reference=str(args.reference),
            membership_sha256=sha256(args.reference),
            original_rows=len(rows),
            excluded_rows=len(rows) - len(output),
            all_parent_audio_and_text_matched=True,
        )
    elif args.action == "eur":
        if not args.transformation:
            parser.error("eur 需要 --transformation")
        frozen = json.loads(args.transformation.read_text())
        pattern = re.compile(frozen["regex"], frozen["flags"])
        replace = lambda match: match["amount"] + " euros"
        for before, after in frozen["checks"].items():
            if pattern.sub(replace, before) != after:
                raise ValueError("冻结 EUR 规则自检失败")
        changed, spans, output = 0, 0, []
        for row in rows:
            text, count = pattern.subn(replace, row["text"])
            changed += bool(count)
            spans += count
            output.append({**row, "text": text})
        save_rows(args.output, output)
        provenance.update(
            changed_rows=changed, replacement_spans=spans, transformation_sha256=sha256(args.transformation)
        )
    else:
        rows = load_durations(rows, args.workers)
        if args.action == "durations":
            output = rows
            save_rows(args.output, output)
            short = [
                {"id": row.get("id"), "audio_length": row["audio_length"], "audio_path": sources(row)}
                for row in rows
                if row["audio_length"] < 1
            ]
            provenance.update(
                min_seconds=min(row["audio_length"] for row in rows),
                under_1s_rows=short,
                under_1s_count=len(short),
                audio_only_header_read=True,
            )
        elif args.action == "generate":
            output = [
                partition(row, replica, args.seed, args.allow_approved_short_clip)
                for row in rows
                for replica in range(2)
            ]
            summary = summarize(output)
            exceptions = [row for row in output if row["approved_subsecond_exception"]]
            if summary["segments_below_1s"] != len(exceptions):
                raise ValueError("生成结果有不足 1 秒的段")
            if exceptions and (len(exceptions) != 2 or any(len(sources(row)) != 1 for row in exceptions)):
                raise ValueError("获批短音频必须恰好两份 K=1 视图")
            save_rows(args.output, output)
            provenance.update(
                seed=args.seed,
                replicas=2,
                algorithm="1s + Dirichlet(1,...,1) * (duration-K)",
                reproduction=True,
                original_script=False,
                statistics=summary,
                approved_subsecond_exception={"id": APPROVED_SHORT_ID, "duration": 0.432, "views": len(exceptions)}
                if exceptions
                else None,
            )
        elif args.action == "stats":
            save_json(args.output, {**provenance, **summarize(rows)})
            return
        else:
            if not args.reference:
                parser.error("compare 需要 --reference")
            reference = summarize(load_durations(read_rows(args.reference), args.workers))
            candidate = summarize(rows)
            k_diff = {k: candidate["K_percent"][k] - reference["K_percent"][k] for k in reference["K_percent"]}
            q_diff = {
                f"p{p}": candidate["segment_seconds"][f"p{p}"] / reference["segment_seconds"][f"p{p}"] - 1
                for p in (10, 50, 90)
            }
            passed = all(abs(v) <= 2 for v in k_diff.values()) and all(abs(v) <= 0.05 for v in q_diff.values())
            save_json(
                args.output,
                {
                    **provenance,
                    "reference": str(args.reference),
                    "reference_sha256": sha256(args.reference),
                    "reference_stats": reference,
                    "candidate_stats": candidate,
                    "K_difference_pp": k_diff,
                    "quantile_relative_difference": q_diff,
                    "thresholds": {"max_K_difference_pp": 2, "max_quantile_relative_difference": 0.05},
                    "passed": passed,
                },
            )
            print(json.dumps({"门检通过": passed, "K占比差pp": k_diff, "分位相对差": q_diff}, ensure_ascii=False))
            if not passed:
                raise SystemExit(2)
            return
    provenance.update(output=str(args.output), output_sha256=sha256(args.output), rows=len(output))
    save_json(args.report, provenance)
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == "__main__":
    main()
