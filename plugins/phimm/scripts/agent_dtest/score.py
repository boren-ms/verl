# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""审计 Agent DTEST 覆盖率，并复算 MoE run_SI_local 的 DT-TER。"""

import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import blobfile as bf

CATALOG = "az://orngwus2cresco/data/boren/data/Evaluation/agent_dtest_20261213_v1/catalog.json"
PROTOCOL = (
    r"(?:ASR(?:_(?:BIASING|LEXICAL|VERBATIM|READABLE))?|AST(?:-COT)?|"
    r"TRANSCRIPTION|TRANSLATION|LEXICAL|VERBATIM|READABLE|TXT)"
)


def read_jsonl(path):
    """读取本地或 Blob 上的 JSONL。"""
    with bf.BlobFile(str(path), "r") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def moe_clean(text):
    """保留 MoE clean_asr_format_tags 对 ASR 协议标签的处理。"""
    if re.search(rf"(?:Audio Language:|</?{PROTOCOL}>|<(?:src|tgt|lang)=[^>]*>)", text, flags=re.I) is None:
        return text
    sections = re.findall(r"<TXT>(.*?)(?:</TXT>|(?=<src=[^>]*>)|$)", text, flags=re.I | re.S)
    if sections:
        text = " ".join(section.strip() for section in sections)
    text = re.sub(r"Audio Language:[^\n]*(?:\n|$)", "", text, flags=re.I)
    text = re.sub(r"<(?:src|tgt|lang)=[^>]*>", "", text, flags=re.I)
    text = re.sub(rf"</?{PROTOCOL}>", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def audit_dataset(rows, manifest, *, language, variant):
    """拒绝重复、缺失、参考被改写以及提示词不符合协议的结果。"""
    references = {row["id"]: row for row in manifest}
    if len(references) != len(manifest):
        raise ValueError("Manifest contains duplicate IDs")
    seen = set()
    errors = references_count = empty_hypotheses = 0
    prompts = collections.Counter()
    tsv = []
    expected_prompt = "Transcribe the audio clip into text.<audio>"
    if variant == "hint":
        expected_prompt += f"\nThe language is {language}."
    for row in rows:
        detail = row["asr_detail"]
        if isinstance(detail, str):
            detail = json.loads(detail)
        identifier = detail["extra_info"]["id"]
        if identifier in seen or identifier not in references:
            raise ValueError(f"Duplicate or unexpected ID: {identifier}")
        seen.add(identifier)
        reference = references[identifier]["text"]
        if row["gts"] != reference:
            raise ValueError(f"Reference changed: {identifier}")
        prompt = detail["prompt"]
        if prompt != [{"content": expected_prompt, "role": "user"}]:
            raise ValueError(f"Unexpected prompt: {identifier}: {prompt!r}")
        prompts[expected_prompt] += 1
        outputs = detail["segment_outputs"]
        hypothesis = moe_clean(" ".join(outputs)).replace("\n", " ")
        empty_hypotheses += not hypothesis.strip()
        errors += row["dter_n_err"]
        references_count += row["dter_n_ref"]
        fields = [identifier, hypothesis, reference]
        tsv.append("\t".join(re.sub(r"[\t\r\n]", " ", field) for field in fields))
    missing = references.keys() - seen
    if missing or references_count <= 0:
        raise ValueError(f"Incomplete corpus: {len(missing)} missing IDs, {references_count} reference tokens")
    result = {
        "manifest": len(manifest),
        "decoded": len(rows),
        "missing": 0,
        "extra": 0,
        "empty_hypotheses": empty_hypotheses,
        "n_err": errors,
        "n_ref": references_count,
        "native_ter": 100 * errors / references_count,
        "prompts": dict(prompts),
    }
    return result, "\n".join(tsv) + "\n"


def replay_score(tsv_path, output_dir, locale):
    """使用已固定的 TER 2.22.1 包，按 MoE 的三列 TSV 参数复算。"""
    from recipe.phimm.reward.asr_inhouse_measure import ensure_pack_dir

    target = next(ensure_pack_dir(None).glob("ter_python_*"))
    environment = dict(os.environ, PYTHONPATH=str(target))
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "getdfmetrics",
        "ter",
        "-i",
        str(tsv_path),
        "-o",
        str(output_dir),
        "--locale",
        locale.lower(),
        "--utt_id_idx",
        "0",
        "--disp_trans_idx",
        "2",
        "--disp_reco_idx",
        "1",
        "--ter_type",
        "disfluencytolerant",
    ]
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
    (output_dir / "getdfmetrics.log").write_text(completed.stdout + completed.stderr)
    ter_match = re.search(r"TER is ([0-9.]+)\. Number", completed.stdout)
    tokens_match = re.search(r"number of tokens is ([0-9.]+)\. There are", completed.stdout)
    if not ter_match or not tokens_match:
        raise ValueError(f"Cannot parse getdfmetrics output: {completed.stdout}")
    return float(ter_match[1]), float(tokens_match[1])


def main():
    """只在全部选定语料覆盖完整且原生计数与 CLI 一致时写出汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--catalog", default=CATALOG)
    parser.add_argument("--variant", choices=("hint", "moe"), default="hint")
    parser.add_argument("--data-sources", nargs="+")
    args = parser.parse_args()
    with bf.BlobFile(args.catalog, "r") as stream:
        catalog = json.load(stream)
    datasets = {"agent_" + item["locale"].lower().replace("-", "_"): item for item in catalog["datasets"]}
    selected = set(args.data_sources or datasets)
    if not selected <= datasets.keys():
        raise ValueError(f"Unknown sources: {selected - datasets.keys()}")
    grouped = collections.defaultdict(list)
    for path in sorted(args.generations.glob("*.jsonl")):
        for row in read_jsonl(path):
            source = row["asr_data_source"]
            if source not in datasets:
                raise ValueError(f"Unknown decoded source: {source}")
            grouped[source].append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.unlink(missing_ok=True)
    results = []
    for source, dataset in datasets.items():
        if source not in selected:
            continue
        result, tsv = audit_dataset(
            grouped[source], read_jsonl(dataset["manifest"]), language=dataset["language"], variant=args.variant
        )
        if result["manifest"] != dataset["recordings"]:
            raise ValueError(f"Manifest count differs from published catalog: {source}")
        tsv_path = args.output_dir / f"{source}_disfluencytolerant_ter.tsv"
        tsv_path.write_text(tsv)
        ter, tokens = replay_score(tsv_path, args.output_dir / f"{source}_si", dataset["locale"])
        if tokens != result["n_ref"] or abs(ter - result["native_ter"]) > 0.01:
            raise ValueError(f"Native and MoE CLI scores differ: {source}: {result}, CLI={ter}, tokens={tokens}")
        result.update(dataset=source, moe_cli_ter=ter, moe_cli_tokens=tokens)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    summary = {
        "variant": args.variant,
        "catalog": args.catalog,
        "complete_agent_suite": selected == datasets.keys(),
        "datasets": results,
        "avg_native": sum(item["native_ter"] for item in results) / len(results),
        "avg_moe_cli": sum(item["moe_cli_ter"] for item in results) / len(results),
        "total_decoded": sum(item["decoded"] for item in results),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
