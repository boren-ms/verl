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

"""审计 DigitSymbol 保存的生成，按 MoE 协议复算 DWER 与 DT-TER。"""

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from plugins.phimm.scripts.agent_dtest.score import moe_clean, read_jsonl
from plugins.phimm.scripts.digitsymbol.prepare import OUTPUT_ROOT

DATASETS = {
    "digitsymbol_numb3rs": "DigitSymbol_Numb3rs_DTEST_FY27Q1_en-US_DTEST_OfflineDataCollection",
    "digitsymbol_incar": "In-Car_DTEST_FY27Q1_DigitSymbol_en-US_DTEST_OfflineDataCollection",
}


def parse_cli_counts(stdout, metric):
    if metric == "dtter":
        patterns = {
            "n_err": r"Number of edits is ([0-9]+)",
            "n_ref": r"number of tokens is ([0-9]+)",
            "n_utterances": r"There are ([0-9]+) data points",
        }
    else:
        patterns = {"n_err": r"#edits\s+([0-9]+)", "n_ref": r"#TxWords\s+([0-9]+)"}
    counts = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, stdout)
        if match is None:
            raise ValueError(f"Missing {metric} {key}: {stdout[-1000:]}")
        counts[key] = int(match.group(1))
    return counts


def run_cli(job):
    pack = job["pack"]
    env = dict(
        os.environ,
        PYTHONPATH=str(pack / "ter_python_2_22_1"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        DOTNET_ROOT=str(pack / "dotnet"),
    )
    executable = pack / "speechinsight_tools_latest/linux-x64/framework-dependent/GetMetrics"
    env["PATH"] = str(pack / "dotnet") + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(executable.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    if job["metric"] == "dtter":
        command = [
            sys.executable,
            "-m",
            "getdfmetrics",
            "ter",
            "-i",
            str(job["tsv"]),
            "-o",
            str(job["out"]),
            "--locale",
            "en-us",
            "--utt_id_idx",
            "0",
            "--disp_trans_idx",
            "2",
            "--disp_reco_idx",
            "1",
            "--ter_type",
            "disfluencytolerant",
        ]
    else:
        command = [
            str(executable),
            "-d",
            "-t",
            str(job["tsv"]),
            "-o",
            str(job["out"]),
            "-l",
            "en-us",
            "--idcol",
            "0",
            "--recocol",
            "1",
            "--transcol",
            "2",
        ]
    cp = subprocess.run(command, env=env, capture_output=True, text=True)
    (job["out"] / "cli.log").write_text(cp.stdout + "\n" + cp.stderr)
    (job["out"] / "command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2))
    if cp.returncode:
        raise RuntimeError(f"Scoring failed ({cp.returncode}): {command}: {cp.stderr[-2000:]}")
    if job["metric"] == "dtter":
        match = re.search(r"TER is ([0-9.eE+\-]+)\. Number", cp.stdout)
        if match is None:
            raise ValueError(f"Missing TER result: {cp.stdout[-1000:]}")
        value = float(match.group(1))
    else:
        # 与 MoE run_SI_local.submit_SI 相同：读取 GetMetrics 的 wer 输出。
        try:
            value = float(cp.stdout.split("wer\t")[-1].split("\t")[0].replace("%", "").replace(",", "."))
        except ValueError:
            parts = cp.stdout.split("\t")
            value = 100 * int(parts[3].split()[0]) / int(parts[5].split()[0])
    return dict(
        dataset=job["dataset"],
        metric=job["metric"],
        counts=parse_cli_counts(cp.stdout, job["metric"]),
        percent=value,
        reference=job["reference"],
        command=command,
        output=str(job["out"]),
    )


def audit_dataset(rows, manifest):
    """校验 UUID、Display 参考、提示词、单段生成及 lexical 字段。"""
    from recipe.phimm.reward.asr_inhouse_measure import _clean_hyp
    from recipe.phimm.reward.asr_response import get_hyp_text

    expected = {record["id"]: record for record in manifest}
    if not expected or len(expected) != len(manifest):
        raise ValueError("Empty manifest or duplicate UUIDs")
    if any(not isinstance(record.get("entity_transcription"), str) for record in manifest):
        raise ValueError("Missing lexical Transcription")
    pairs, prompts, errors, references, cleanup_diff = [], {}, 0, 0, 0
    seen = set()
    for row in rows:
        detail = row["asr_detail"]
        if isinstance(detail, str):
            detail = json.loads(detail)
        identifier = detail["extra_info"]["id"]
        if identifier in seen or identifier not in expected:
            raise ValueError(f"Duplicate or unexpected UUID: {identifier}")
        seen.add(identifier)
        if row["gts"] != expected[identifier]["text"]:
            raise ValueError(f"Changed Display reference: {identifier}")
        segments = detail.get("segment_outputs", [row["output"]])
        if len(segments) != 1:
            raise ValueError(f"Unexpected segments: {identifier}")
        hypothesis = moe_clean(" ".join(segments)).replace("\n", " ")
        cleanup_diff += _clean_hyp(get_hyp_text(segments)) != hypothesis
        pairs.append((identifier, hypothesis))
        prompt = row["input"]
        if not (
            "Transcribe the audio clip into text." in prompt
            and "The language is English." in prompt
            and "verbatim" not in prompt.lower()
        ):
            raise ValueError(f"Unexpected prompt: {identifier}")
        prompts[prompt] = prompts.get(prompt, 0) + 1
        errors += row["dter_n_err"]
        references += row["dter_n_ref"]
    if seen != set(expected) or references <= 0:
        raise ValueError("Incomplete UUID coverage or zero reference tokens")
    return dict(
        rows=len(rows),
        prompts=prompts,
        native_dtter_percent=100 * errors / references,
        native_n_err=errors,
        native_n_ref=references,
        hyp_cleanup_diff=cleanup_diff,
        empty_hyp=sum(not hypothesis.strip() for _, hypothesis in pairs),
    ), pairs


def main():
    from recipe.phimm.reward.asr_inhouse_measure import ensure_pack_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-root", default=OUTPUT_ROOT)
    parser.add_argument("--pack-dir", type=Path)
    parser.add_argument("--metrics", nargs="+", choices=("dtter", "dwer"), default=["dtter", "dwer"])
    args = parser.parse_args()
    out, base = args.output_dir, args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    pack = args.pack_dir or ensure_pack_dir(None)
    cfg = OmegaConf.load(base / "effective_config.yaml")
    if not cfg.trainer.val_only or cfg.asr.context_aware.enable:
        raise ValueError("Expected context-free evaluation")
    if cfg.actor_rollout_ref.model.lora_rank != 0 or cfg.actor_rollout_ref.rollout.val_kwargs.do_sample:
        raise ValueError("Expected full-model greedy decoding")
    (out / "effective_config.yaml").write_bytes((base / "effective_config.yaml").read_bytes())
    records, jobs = [], []
    for source, domain in DATASETS.items():
        manifest = read_jsonl(f"{args.manifest_root}/en-US/{domain}.jsonl")
        expected = {record["id"]: record for record in manifest}
        path = base / "val_data_gen" / source / "0.jsonl"
        audit, pairs = audit_dataset(read_jsonl(path), manifest)
        target = out / source
        target.mkdir(exist_ok=True)
        with (target / "hyps.jsonl").open("w") as stream:
            for uid, hyp in pairs:
                stream.write(
                    json.dumps(
                        dict(
                            id=uid,
                            hyp=hyp,
                            display_ref=expected[uid]["text"],
                            lexical_ref=expected[uid]["entity_transcription"],
                            run=base.name,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        for metric, reference, key in [
            ("dtter", "DisplayTranscription", "text"),
            ("dwer", "Transcription", "entity_transcription"),
        ]:
            if metric not in args.metrics:
                continue
            metric_out = target / metric
            metric_out.mkdir(exist_ok=True)
            tsv = target / (metric + ".tsv")
            with tsv.open("w", newline="") as stream:
                csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(
                    tuple(re.sub(r"[\t\r\n]", " ", field) for field in (uid, hyp, expected[uid][key]))
                    for uid, hyp in pairs
                )
            jobs.append(dict(dataset=source, metric=metric, reference=reference, tsv=tsv, out=metric_out, pack=pack))
        records.append(
            dict(
                dataset=source,
                source_dataset=domain,
                run=base.name,
                decoded_path=str(path),
                decoded_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                **audit,
            )
        )
    with cf.ThreadPoolExecutor(2) as pool:
        metrics = list(pool.map(run_cli, jobs))
    for rec in records:
        rec["metrics"] = [metric for metric in metrics if metric["dataset"] == rec["dataset"]]
        if "dtter" in args.metrics:
            dt_metric = next(metric for metric in rec["metrics"] if metric["metric"] == "dtter")
            if dt_metric["counts"]["n_utterances"] != rec["rows"]:
                raise ValueError("DT-TER official replay lost utterances")
            rec["native_minus_cli_dtter_pp"] = rec["native_dtter_percent"] - dt_metric["percent"]
            rec["native_minus_cli_n_err"] = rec["native_n_err"] - dt_metric["counts"]["n_err"]
            rec["native_minus_cli_n_ref"] = rec["native_n_ref"] - dt_metric["counts"]["n_ref"]
        if rec["dataset"] == "digitsymbol_numb3rs" and "dwer" in args.metrics:
            dwer = next(metric["percent"] for metric in rec["metrics"] if metric["metric"] == "dwer")
            rec["verl_minus_moe_dwer_pp"] = dwer - 10.02
            rec["within_0_10pp"] = abs(dwer - 10.02) <= 0.10
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    result = dict(
        run=base.name,
        checkpoint=cfg.actor_rollout_ref.model.path,
        reference_moe_dwer=10.02,
        reference_txflow_is_dataset_id=True,
        reference_metric_provenance=(
            "MoE 默认输入：GetMetrics -d + Transcription；10.02 无原始 run，按给定目标直接对齐"
        ),
        ter_version="2.22.1",
        getmetrics_version="2.28.4.0",
        locale="en-us",
        effective_config_sha256=hashlib.sha256((base / "effective_config.yaml").read_bytes()).hexdigest(),
        val_kwargs=OmegaConf.to_container(cfg.actor_rollout_ref.rollout.val_kwargs, resolve=True),
        records=records,
    )
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
