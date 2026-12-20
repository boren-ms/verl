"""在远程单线程准备 b2_2nd33 同场会相邻 org 父录音；不启动训练。"""

import argparse
import ast
import hashlib
import io
import json
import os
import random
import re
import tempfile
from collections import defaultdict
from collections.abc import Sequence as SequenceABC
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np
import soundfile as sf

ORG_URI = "az://orngwus2cresco/data/boren/data/Training/quartr_b2_2nd33_split_20261215_v1/quartr_b2_2nd33_org.jsonl"
DESTINATION = "az://orngwus2cresco/data/boren/data/Training/quartr_b2_2nd33_lf_rml_20261219_v1/"
RS6 = "152a26f3ce25318e1f241e14c51e5bcd9f566ddd"


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "p5": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "below_2s_fraction": float((values < 2).mean()),
        "below_3s_fraction": float((values < 3).mean()),
    }


def pressure_guard():
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    if available < 64 * 1024 * 1024:
        raise RuntimeError("可用内存不足64 GiB，停止")
    for resource, limit in (("io", 5), ("memory", 1)):
        pressure = float(re.search(r"some avg10=([\d.]+)", Path(f"/proc/pressure/{resource}").read_text())[1])
        if pressure >= limit:
            raise RuntimeError(f"{resource} 压力过高，停止")


def make_candidates(rows):
    events = defaultdict(list)
    for source_index, row in enumerate(rows):
        match = re.fullmatch(r"event_(\d+)(?:_chunk_\d+)?_seg\d+(?:_[\w.-]+)?", row["id"])
        if not match or match[1] != str(row["event_id"]):
            raise ValueError("无法验证 org 的原始场会顺序")
        if not isinstance(row["text"], str) or not isinstance(row["audio_path"], str):
            raise ValueError("org 参考或音频路径无效")
        if not np.isfinite(row["audio_length"]) or row["audio_length"] <= 0:
            raise ValueError("org 时长无效")
        events[str(row["event_id"])].append((source_index, row))
    candidates = []
    rejected = {"over_90s": 0, "event_tail_below_60s": 0}
    for event_id, indexed in events.items():
        if len({row["id"] for _, row in indexed}) != len(indexed):
            raise ValueError("同场会存在重复 org 行")
        for start in range(len(indexed)):
            components = []
            seconds = 0.0
            for source_index, row in indexed[start:]:
                components.append((source_index, row))
                seconds += row["audio_length"]
                if seconds >= 60:
                    break
            if seconds > 90:
                rejected["over_90s"] += 1
                continue
            if seconds < 60:
                rejected["event_tail_below_60s"] += 1
                continue
            candidates.append((event_id, components))
    return candidates, rejected


class OneRow:
    def __init__(self, row, index):
        self.row = row
        self.index = index

    def map(self, function, **kwargs):
        return {**self.row, **function(self.row, self.index)}


def pinned_split(source_root):
    namespace = {"SequenceABC": SequenceABC, "random": random}
    exec(compile((source_root / "audio_source.py").read_text(), "rs6/audio_source.py", "exec"), namespace)
    tree = ast.parse((source_root / "dataset.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "random_split")
    exec(compile(ast.Module(body=[function], type_ignores=[]), "rs6/dataset.py", "exec"), namespace)
    return namespace["random_split"]


def prepare(args):
    if os.getpriority(os.PRIO_PROCESS, 0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("必须 nice19 且隐藏 GPU")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"必须限制 {variable}=1")
    pressure_guard()
    args.output.mkdir(parents=True, exist_ok=False)
    with bf.BlobFile(args.org, "rb") as stream:
        original_bytes = stream.read()
    rows = [json.loads(line) for line in original_bytes.splitlines() if line.strip()]
    candidates, rejected = make_candidates(rows)
    parent_count = round(len(rows) * 2 / 3)
    if len(candidates) < parent_count:
        raise ValueError("相邻合法父组合不足以达到40:60；不得静默重复采样")
    generator = random.Random(args.seed)
    selected = generator.sample(candidates, parent_count)
    parents = []
    appearances = np.zeros(len(rows), dtype=int)
    for ordinal, (event_id, components) in enumerate(selected):
        indices = [index for index, _ in components]
        originals = [row for _, row in components]
        appearances[indices] += 1
        parents.append(
            {
                "id": f"b2_2nd33-rml-{ordinal:06d}",
                "event_id": event_id,
                "audio_path": ";".join(row["audio_path"] for row in originals),
                "text": " ".join(row["text"] for row in originals),
                "audio_length": sum(row["audio_length"] for row in originals),
                "language": "English",
                "keywords": list(dict.fromkeys(keyword for row in originals for keyword in row.get("keywords", []))),
                "source_indices": indices,
                "source_ids": [row["id"] for row in originals],
                "random_merge_count": len(originals),
            }
        )
    split = pinned_split(args.pinned_source)
    segments = []
    for index, row in enumerate(parents):
        candidate = split(OneRow(row, index), count=[10, 10], seed=42, mode="even_jitter", jitter=0.2)
        bounds = [
            tuple(map(float, path.rsplit("#", 1)[1].replace("%", "").split(":"))) for path in candidate["audio_path"]
        ]
        if len(bounds) != 10 or bounds[0][0] != 0 or bounds[-1][1] != 100:
            raise ValueError("K10 未覆盖整个父录音")
        if any(left[1] != right[0] for left, right in zip(bounds, bounds[1:], strict=False)):
            raise ValueError("K10 切点不连续")
        if candidate["text"] != row["text"]:
            raise ValueError("K10 改动整父参考")
        segments.extend((end - start) * row["audio_length"] / 100 for start, end in bounds)
    from recipe.phimm.utils.audio import load_raw_audio

    decode_checks = []
    for index in generator.sample(range(len(parents)), 10):
        pressure_guard()
        parent = parents[index]
        pieces = []
        with tempfile.TemporaryDirectory(dir=args.output, prefix="decode-") as temporary:
            local_paths = []
            for source_index in parent["source_indices"]:
                source = rows[source_index]
                with bf.BlobFile(source["audio_path"], "rb") as stream:
                    encoded = stream.read()
                audio, sample_rate = sf.read(io.BytesIO(encoded), dtype="float64")
                if sample_rate != 16000 or audio.ndim != 1 or len(audio) != round(source["audio_length"] * 16000):
                    raise ValueError("org 真实解码与 manifest 不符")
                pieces.append(audio)
                local_path = Path(temporary) / f"{source_index}.wav"
                local_path.write_bytes(encoded)
                local_paths.append(str(local_path))
            expected = np.concatenate(pieces)
            actual, sample_rate = load_raw_audio({"audio_path": ";".join(local_paths)})
        if sample_rate != 16000 or not np.array_equal(expected, actual):
            raise ValueError("生产 loader 拼接不是逐采样无损")
        decode_checks.append(
            {
                "id": parent["id"],
                "event_id": parent["event_id"],
                "source_ids": parent["source_ids"],
                "audio_length": len(actual) / sample_rate,
                "samples": len(actual),
                "sample_rate": sample_rate,
                "pcm_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
                "equal_samples": True,
            }
        )
        print(json.dumps(decode_checks[-1], ensure_ascii=False), flush=True)
    manifest = args.output / "quartr_b2_2nd33_lf_rml.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in parents))
    receipt = {
        "timestamp": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "research_line": True,
        "training_started": False,
        "org_uri": args.org,
        "org_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "org_rows": len(rows),
        "events": len({row["event_id"] for row in rows}),
        "eligible_parent_combinations": len(candidates),
        "rejected_parent_starts": rejected,
        "parent_count": len(parents),
        "k1_count": len(rows),
        "mixed_count": len(parents) + len(rows),
        "parent_fraction": len(parents) / (len(parents) + len(rows)),
        "parent_seconds": summarize([row["audio_length"] for row in parents]),
        "parent_components": summarize([row["random_merge_count"] for row in parents]),
        "k10_segment_seconds": summarize(segments),
        "k1_seconds": summarize([row["audio_length"] for row in rows]),
        "mixed_segment_seconds": summarize(segments + [row["audio_length"] for row in rows]),
        "org_appearances_in_parents": summarize(appearances),
        "unused_org_in_parents": int((appearances == 0).sum()),
        "mean_segments_per_mixed_row": (len(segments) + len(rows)) / (len(parents) + len(rows)),
        "decode_checks": decode_checks,
        "decode_method": (
            "原始对象字节先经 BlobFile 单线程读取至远程临时 WAV，再由生产 load_raw_audio 拼接，"
            "与逐条 soundfile 解码 concat 逐采样比较；未覆盖 bbb 远程缓存传输"
        ),
        "split": {"revision": RS6, "count": [10, 10], "mode": "even_jitter", "jitter": 0.2, "seed": 42},
        "split_source_sha256": {
            name: hashlib.sha256((args.pinned_source / name).read_bytes()).hexdigest()
            for name in ("dataset.py", "audio_source.py")
        },
        "manifest_uri": DESTINATION + manifest.name,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": args.seed,
        "published": args.publish,
    }
    report = args.output / "data-receipt.json"
    report.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    if args.publish:
        for local in (manifest, report):
            uri = DESTINATION + local.name
            if bf.exists(uri):
                with bf.BlobFile(uri, "rb") as stream:
                    if stream.read() != local.read_bytes():
                        raise RuntimeError("不可覆盖已有的不同内容")
            else:
                with bf.BlobFile(uri, "wb") as stream:
                    stream.write(local.read_bytes())
            with bf.BlobFile(uri, "rb") as stream:
                if stream.read() != local.read_bytes():
                    raise RuntimeError("发布读回不一致")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default=ORG_URI)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pinned-source", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--publish", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
