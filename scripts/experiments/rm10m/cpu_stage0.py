"""独立 0 GPU Job：只读 seed 资产，并在远程准备 RM10M 清单。"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
from legacy_helpers import BLOB, SOURCES, digest

ROOT = Path("/work/rm10m")
ASSETS = ROOT / "seed"
DEST = "az://orngwus2cresco/data/boren/outputs/v2611/rm10m-prep-20261225/"
SEED = (
    "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/"
    "fast-llm-2611-qwen3-5-9b-s2-vi-vn-it-it-flashenc-s2init-sft-only-contlora-mtpunfrozen-adapterfrozen-40steps-bv-notxt-lid/"
    "40_merged/qwen_hf/"
)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if os.environ.get("RM10M_COLLECT_ONLY") == "1":
        for name in ("length-preflight.json", "parent-summary.json"):
            with bf.BlobFile(DEST + name, "r") as stream:
                print(json.dumps({"artifact": name, "content": json.load(stream)}, ensure_ascii=False), flush=True)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RM10M_SUMMARY_ONLY") == "1":
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("summarize_parents.py"))], check=True)
        return
    ASSETS.mkdir(exist_ok=True)
    evidence = {
        "observed": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "timezone_basis": "America/Los_Angeles，IANA tzdata",
        "seed_uri": SEED,
        "assets": {},
        "gpu_count_requested": 0,
    }
    for name in (
        "config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "processing_qwen3_5_audio.py",
        "configuration_qwen3_5_audio.py",
        "cascade_encoder.py",
    ):
        uri = SEED + name
        if bf.exists(uri):
            path = ASSETS / name
            bf.copy(uri, str(path))
            evidence["assets"][name] = {"sha256": digest(path), "bytes": path.stat().st_size}
            if name.endswith(".json") and name != "tokenizer.json":
                evidence["assets"][name]["content"] = json.loads(path.read_text())
    (ROOT / "seed-preflight.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    seed_report = "seed-preflight-length.json" if os.environ.get("RM10M_AUDIT_ONLY") == "1" else "seed-preflight.json"
    bf.copy(str(ROOT / "seed-preflight.json"), DEST + seed_report)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)
    if os.environ.get("RM10M_AUDIT_ONLY") == "1":
        (ROOT / "cache").mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("length_audit.py"))], check=True)
        return
    org = ROOT / "org"
    org.mkdir(exist_ok=True)
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    locations = {
        "earnings": BLOB + "2611v2s3a_eur_full_verb_v1/earnings_org.jsonl",
        "fisher": BLOB + "earnings_fl_fisher_split_20261130_v1/fisher_org.jsonl",
        "fl": BLOB + "earnings_fl_fisher_split_20261130_v1/fl_org.jsonl",
        "quartr": BLOB + "2611v2s3a_eur_full_verb_v1/quartr_b2_1st74_org.jsonl",
        "ml1k": "az://orngwus2cresco/data/speech/users/boren/foreign_language_1k_09e24427354c1064/train_1k.jsonl",
    }
    for name, _, _ in SOURCES:
        target = org / (name + "-org.jsonl")
        bf.copy(locations[name], str(target))
        print(
            json.dumps(
                {
                    "source": name,
                    "input_uri": locations[name],
                    "bytes": target.stat().st_size,
                    "sha256": digest(target),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("prepare_rm10m.py")),
        "--repo",
        "/work/repo",
        "--org",
        str(org),
        "--cache",
        str(cache),
        "--root",
        str(ROOT / "data"),
        "--base",
        "bfe9d12c7552beccdbc56b0bcfa4f160424cf31d",
        "--publish",
    ]
    subprocess.run(command, check=True)
    bf.copy(str(ROOT / "data/preflight.json"), DEST + "data-preflight.json")
    print("RM10M 父清单已发布并逐文件远端回读核验 SHA256。", flush=True)


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
