"""远程 CPU 长度审计；无词级对齐时报告包含范围，不伪造段参考。"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np
from legacy_helpers import SOURCES, cached, production_split, read_rows
from prepare_rm10m import split_parent, summarize
from tokenizers import Tokenizer

ROOT = Path("/work/rm10m")
URI = "az://orngwus2cresco/data/boren/data/Training/random_merge_10m_segcf_20261225_v1/"
OUTPUT = "az://orngwus2cresco/data/boren/outputs/v2611/rm10m-prep-20261225/length-preflight.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--repo", type=Path, default=Path("/work/repo"))
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.root / "seed/tokenizer.json"))
    splitter = production_split(args.repo)
    report = {
        "observed": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "timezone_basis": "America/Los_Angeles，IANA tzdata",
        "reference_limitation": (
            "无词时间戳；lower 为整条落在段内的 org 参考，upper 为与段有交集的 org 参考；均不冒充词级对齐段参考。"
        ),
        "response_length_limit": 768,
        "sources": {},
        "blocker": False,
    }
    token_cache = {}
    for name, quota, _ in SOURCES:
        path = args.root / "data" / (name + "_rml_org.jsonl.gz")
        if not path.exists():
            path = cached(URI + path.name, args.root / "cache")
        stats = {
            k: {
                "seconds": [],
                "words_lower": [],
                "words_upper": [],
                "exact_lower_gt768": 0,
                "exact_upper_gt768": 0,
                "component_token_sum_lower": [],
                "component_token_sum_upper": [],
                "examples": [],
            }
            for k in (10, 20)
        }
        for ordinal, row in enumerate(read_rows(path)):
            meta = json.loads(row["random_merge_metadata_json"])
            refs = meta["source_references"]
            seconds = np.asarray(meta["source_seconds"], dtype=float)
            boundaries = np.r_[0.0, seconds.cumsum()]
            words = np.r_[0, np.cumsum([len(text.split()) for text in refs])]
            token_lengths = []
            for text in refs:
                if text not in token_cache:
                    token_cache[text] = len(tokenizer.encode(text, add_special_tokens=False).ids)
                token_lengths.append(token_cache[text])
            tokens = np.r_[0, np.cumsum(token_lengths)]
            for count, values in stats.items():
                cuts, durations = split_parent(splitter, row, ordinal, count)
                values["seconds"].extend(durations)
                for segment, (start_pct, end_pct) in enumerate(cuts):
                    start, end = start_pct * row["audio_length"] / 100, end_pct * row["audio_length"] / 100
                    lower_start = int(np.searchsorted(boundaries[:-1], start, side="left"))
                    lower_end = int(np.searchsorted(boundaries[1:], end + 1e-8, side="right"))
                    upper_start = int(np.searchsorted(boundaries[1:], start + 1e-8, side="right"))
                    upper_end = int(np.searchsorted(boundaries[:-1], end - 1e-8, side="left"))
                    lower_end = max(lower_start, lower_end)
                    values["words_lower"].append(int(words[lower_end] - words[lower_start]))
                    values["words_upper"].append(int(words[upper_end] - words[upper_start]))
                    lo = int(tokens[lower_end] - tokens[lower_start])
                    hi = int(tokens[upper_end] - tokens[upper_start])
                    values["component_token_sum_lower"].append(lo)
                    values["component_token_sum_upper"].append(hi)
                    # 组合参考重新精确 tokenize，避免以 component token 和当作精确拼接 token 数。
                    if lo > 700 or hi > 700:
                        exact_lo = len(
                            tokenizer.encode(" ".join(refs[lower_start:lower_end]), add_special_tokens=False).ids
                        )
                        exact_hi = len(
                            tokenizer.encode(" ".join(refs[upper_start:upper_end]), add_special_tokens=False).ids
                        )
                        values["exact_lower_gt768"] += exact_lo > 768
                        values["exact_upper_gt768"] += exact_hi > 768
                        if exact_lo > 768 and len(values["examples"]) < 10:
                            values["examples"].append(
                                {
                                    "parent_id": row["id"],
                                    "ordinal": ordinal,
                                    "segment": segment,
                                    "seconds": durations[segment],
                                    "exact_lower_tokens": exact_lo,
                                    "exact_upper_tokens": exact_hi,
                                    "languages": meta["source_languages"][lower_start:lower_end],
                                }
                            )
                if ordinal == 0:
                    assert len(durations) == count
            if ordinal and ordinal % 5000 == 0:
                print(json.dumps({"source": name, "completed_parents": ordinal}, ensure_ascii=False), flush=True)
        report["sources"][name] = {}
        for count, values in stats.items():
            n = len(values["seconds"])
            result = {
                key: summarize(value) if isinstance(value, list) and key != "examples" else value
                for key, value in values.items()
            }
            result["exact_lower_gt768_fraction"] = values["exact_lower_gt768"] / n
            result["exact_upper_gt768_fraction"] = values["exact_upper_gt768"] / n
            result["audio_tokens_max"] = math.ceil(((int(max(values["seconds"]) * 16000) - 400) // 160 + 1) / 8)
            report["sources"][name][str(count)] = result
            report["blocker"] |= values["exact_lower_gt768"] > 0
        target = args.root / "length-preflight.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        bf.copy(str(target), OUTPUT, overwrite=True)
        print(
            json.dumps(
                {
                    "source": name,
                    "blocker": report["blocker"],
                    "K10_lower_gt768": stats[10]["exact_lower_gt768"],
                    "K20_lower_gt768": stats[20]["exact_lower_gt768"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if report["blocker"]:
            print("发现段内完整 org 参考已超过 768 token，立即停止预检并禁止提交 smoke。", flush=True)
            return


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
