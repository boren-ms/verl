# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bo Ren

"""远程0 GPU核验RM10M真实random_split后缀与duration_scale_cap=30分布。"""

import gzip
import json
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np
from legacy_helpers import SOURCES, OneRow, production_split
from segment_cf import duration_scales

DATA = "az://orngwus2cresco/data/boren/data/Training/random_merge_10m_segcf_20261225_v1/"
DEST = "az://orngwus2cresco/data/boren/outputs/v2611/rm10m-prep-20261225/duration-audit.json"


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "p5_p50_p95": np.percentile(values, [5, 50, 95]).tolist(),
        "min": float(values.min()),
        "max": float(values.max()),
        "clipped_count": int((values >= 30).sum()),
        "clipped_fraction": float((values >= 30).mean()),
    }


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    root = Path("/work/repo")
    (root / "plugins/phimm/src/recipe/phimm/data").mkdir(parents=True, exist_ok=True)
    (root / "verl").mkdir(exist_ok=True)
    for name, target in (
        ("dataset.py", root / "plugins/phimm/src/recipe/phimm/data/dataset.py"),
        ("audio_source.py", root / "verl/audio_source.py"),
    ):
        target.write_bytes((Path("/bundle") / name).read_bytes())
    split = production_split(root)
    report = {
        "observed": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "timezone_basis": "America/Los_Angeles，IANA tzdata",
        "sources": {},
        "cap": 30,
        "invalid_suffix_count": 0,
        "gpu_requested": 0,
        "note": "全量70622个父分别用训练同一random_split(count=10/20,seed=42,even_jitter=.2)核验；不读取音频。",
    }
    combined = {k: [] for k in (10, 20)}
    for source, quota, _ in SOURCES:
        values = {k: [] for k in (10, 20)}
        examples = {}
        count = 0
        with bf.BlobFile(DATA + source + "_rml_org.jsonl.gz", "rb") as raw:
            with gzip.GzipFile(fileobj=raw) as stream:
                for ordinal, line in enumerate(stream):
                    row = json.loads(line)
                    for k in (10, 20):
                        result = split(OneRow(row, ordinal), count=[k, k], seed=42, mode="even_jitter", jitter=0.2)
                        paths = result["audio_path"]
                        assert len(paths) == k
                        suffixes = ["#" + path.rpartition("#")[2] for path in paths]
                        assert all(re.fullmatch(r"#[-+0-9.eE]+%:[-+0-9.eE]+%", s) for s in suffixes)
                        scales = duration_scales(paths, 30)
                        fractions = [
                            float(s[1:].split(":")[1][:-1]) - float(s[1:].split(":")[0][:-1]) for s in suffixes
                        ]
                        assert abs(sum(fractions) - 100) < 1e-8 and min(fractions) > 0
                        actual_seconds = [f * row["audio_length"] / 100 for f in fractions]
                        expected = [min(30, row["audio_length"] / seconds) for seconds in actual_seconds]
                        assert np.allclose(scales, expected, rtol=1e-12, atol=1e-12)
                        values[k].extend(scales)
                        if ordinal == 0:
                            examples[str(k)] = {
                                "parent_id": row["id"],
                                "parent_seconds": row["audio_length"],
                                "suffixes": suffixes,
                                "seconds": actual_seconds,
                                "scales": scales,
                            }
                    count += 1
        assert count == quota, (source, count, quota)
        report["sources"][source] = {
            "parents": count,
            "scales": {str(k): describe(v) for k, v in values.items()},
            "examples": examples,
        }
        for k in (10, 20):
            combined[k].extend(values[k])
        print(
            json.dumps(
                {"source": source, "parents": count, "status": "后缀及实际时长比例全部通过"}, ensure_ascii=False
            ),
            flush=True,
        )
    report["aggregate"] = {str(k): describe(v) for k, v in combined.items()}
    report["completed"] = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z")
    path = Path("/work/duration-audit.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    bf.copy(str(path), DEST, overwrite=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
