# Copyright 2026 Bo Ren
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
"""Complete ja/ko Display WER using the user-authorized MoE ShortAudio TSV refs.

Keep the original lexical replay immutable. Only references come from the
historical run; hypotheses always come from this task's saved S3A decoding.
"""

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_tsv(path, count):
    with Path(path).open() as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    assert len(rows) == count and all(len(row) == 3 for row in rows)
    keyed = {row[0]: row for row in rows}
    assert len(keyed) == count
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-replay", type=Path, required=True)
    parser.add_argument("--historical-artifacts", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--wfst-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base_path = args.base_replay / "summary.json"
    base = json.loads(base_path.read_text())
    terminal = json.loads((args.base_replay.parent / "terminal.json").read_text())
    catalog = json.loads((HERE / "catalog.json").read_text())
    assert terminal["status"] == "SUCCEEDED"
    assert terminal["submission_id"] == base["submission_id"] == "short-audio-s3a-20261208"
    assert base["all_uuid_coverage_verified"] and base["model"] == catalog["model"]
    assert len(base["datasets"]) == 12 and sum(r["recordings"] for r in base["datasets"]) == 11798
    assert args.output.resolve() != args.base_replay.resolve()
    details_path = args.base_replay.parent / "val_data_gen/0.jsonl"
    assert sha(details_path) == base["source_details_sha256"]
    response_spec = importlib.util.spec_from_file_location(
        "asr_response", HERE / "../../src/recipe/phimm/reward/asr_response.py"
    )
    response_module = importlib.util.module_from_spec(response_spec)
    response_spec.loader.exec_module(response_module)
    generated = {}
    for line in details_path.read_text().splitlines():
        item = json.loads(line)
        detail = item["asr_detail"]
        detail = json.loads(detail) if isinstance(detail, str) else detail
        key = item["asr_data_source"], str(detail["extra_info"]["id"])
        assert key not in generated
        generated[key] = item, detail
    assert len(generated) == 11798
    artifacts = json.loads((args.historical_artifacts / "input_artifact_receipts.json").read_text())
    catalog_rows = {e["Dataset"]: e for e in catalog["datasets"]}
    manifest = json.loads((HERE / "../../src/recipe/phimm/reward/speechinsight_tools_manifest.json").read_text())
    binary = args.pack / "speechinsight_tools_latest" / manifest["get_metrics"]["path"]
    assert sha(binary) == manifest["get_metrics"]["sha256"]
    assert (
        "Microsoft.Speech.ASR.Metrics.Metrics.NetCore.AnyCPU/2.28.4.0"
        in json.loads(binary.with_name("GetMetrics.deps.json").read_text())["libraries"]
    )
    resources = json.loads(args.wfst_receipt.read_text())
    verified_resources = {}
    for name, digest in resources["sha256"].items():
        if name.startswith(("ja/", "ko/")):
            path = binary.parent / "wfst" / name
            assert sha(path) == digest
            verified_resources[name] = digest
    assert any(k.startswith("ja/") for k in verified_resources)
    assert any(k.startswith("ko/") for k in verified_resources)
    env = os.environ.copy()
    env.update(DOTNET_ROOT=str(args.pack / "dotnet"), DOTNET_SYSTEM_GLOBALIZATION_INVARIANT="false")
    env["PATH"] = str(args.pack / "dotnet") + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(binary.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    result = copy.deepcopy(base)
    args.output.mkdir(parents=True, exist_ok=True)
    for row in result["datasets"]:
        entry = catalog_rows[row["dataset"]]
        assert row["manifest_sha256"] == entry["manifest_sha256"]
        old_tsv = args.base_replay / entry["data_source"] / "display.tsv"
        assert sha(old_tsv) == row["tsv_sha256"]
        original = read_tsv(old_tsv, row["recordings"])
        locale = row["locale"]
        if locale not in ("ja-JP", "ko-KR"):
            receipt_dir = old_tsv.parent
            receipt = json.loads((receipt_dir / "score_receipt.json").read_text())
            assert receipt["fingerprint"]["tsv_sha256"] == sha(old_tsv)
            assert receipt["fingerprint"]["binary_sha256"] == sha(binary)
            for name, key in (
                ("stdout.txt", "stdout_sha256"),
                ("stderr.txt", "stderr_sha256"),
                ("UtteranceResults.json", "utterance_results_sha256"),
            ):
                assert sha(receipt_dir / name) == receipt[key]
            assert row["display_wer_percent"] == 100 * receipt["edits"] / receipt["reference_units"]
            continue
        assert row["display_wer_percent"] is None and all(not r[2].strip() for r in original.values())
        historical_path = args.historical_artifacts / f"{locale}_input.tsv"
        artifact = next(a for a in artifacts if Path(a["local_file"]).name == historical_path.name)
        assert sha(historical_path) == artifact["sha256"]
        historical = read_tsv(historical_path, row["recordings"])
        assert original.keys() == historical.keys() and all(r[2].strip() for r in historical.values())
        for uid, original_row in original.items():
            item, detail = generated[entry["data_source"], uid]
            hyp = response_module.get_hyp_text(detail["segment_outputs"])
            assert re.sub(r"\s+", " ", hyp).strip() == original_row[1]
            assert not detail["extra_info"]["entity_transcription"].strip()
            assert re.sub(r"\s+", " ", item["gts"]).strip() == re.sub(r"\s+", " ", historical[uid][2]).strip()
        out = args.output / entry["data_source"]
        out.mkdir(exist_ok=True)
        tsv = out / "display.tsv"
        with tsv.open("w", newline="") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(
                [uid, r[1], historical[uid][2]] for uid, r in original.items()
            )
        cmd = [
            str(binary.resolve()),
            "-d",
            "-t",
            str(tsv.resolve()),
            "-o",
            str(out.resolve()),
            "-l",
            entry["reference_locale"],
            "--idcol",
            "0",
            "--recocol",
            "1",
            "--transcol",
            "2",
        ]
        provenance = dict(
            source_uri=artifact["source"],
            historical_tsv_sha256=artifact["sha256"],
            historical_model="viv4 step20 (reference text only; no historical predictions used)",
            historical_reference_column=2,
            original_lexical_preserved_empty=True,
            authorization="User requested the same reference as MoE ShortAudio",
        )
        fingerprint = dict(
            tsv_sha256=sha(tsv),
            binary_sha256=sha(binary),
            command=cmd,
            protocol="moe-shortaudio-historical-tsv-ref-v1",
            reference_provenance=provenance,
            verified_resources=verified_resources,
            base_summary_sha256=sha(base_path),
        )
        receipt_path = out / "score_receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt["fingerprint"] == fingerprint, "Existing scoring receipt has a different fingerprint"
        else:
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            (out / "stdout.txt").write_text(run.stdout)
            (out / "stderr.txt").write_text(run.stderr)
            (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
            assert run.returncode == 0, run.stderr
            assert not re.search(
                r"normalize fail|does not exist|not found|unhandled exception", run.stdout + run.stderr, re.I
            )
            lines = [s for s in run.stdout.splitlines() if "wer\t" in s and "#TxWords\t" in s and "#edits\t" in s]
            assert len(lines) == 1

            def count(label, summary_line=lines[0]):
                raw = re.search(re.escape(label) + r"\t([^\t\r\n]+)", summary_line).group(1)
                return int("".join(str(unicodedata.digit(c)) for c in raw if c.isdecimal()))

            edits, words = count("#edits"), count("#TxWords")
            assert words > 0
            receipt = dict(
                fingerprint=fingerprint,
                edits=edits,
                reference_units=words,
                display_wer_percent=100 * edits / words,
                stdout_sha256=sha(out / "stdout.txt"),
                stderr_sha256=sha(out / "stderr.txt"),
            )
            receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        assert sha(out / "stdout.txt") == receipt["stdout_sha256"]
        assert sha(out / "stderr.txt") == receipt["stderr_sha256"]
        scored = json.loads((out / "UtteranceResults.json").read_text())
        assert len(scored) == len(original)
        assert {str(r["UtteranceId"]) for r in scored} == original.keys()
        receipt.update(
            uuid_coverage_verified=True,
            recordings=len(scored),
            utterance_results_sha256=sha(out / "UtteranceResults.json"),
        )
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        row.update(
            display_wer_percent=receipt["display_wer_percent"],
            display_wer_edits=receipt["edits"],
            display_wer_reference_units=receipt["reference_units"],
            display_wer_status="Verified",
            speechinsight_uuid_coverage_verified=True,
            pending_reason=None,
            display_wer_delta_pp=receipt["display_wer_percent"] - row["reference_percent"],
            tsv_sha256=sha(tsv),
            scoring_output=str(out.resolve()),
            reference_provenance=provenance,
        )
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in ("locale", "display_wer_percent", "display_wer_edits", "display_wer_reference_units")
                }
            ),
            flush=True,
        )
    result["reference_protocol"] = "MoE ShortAudio: ten original lexical sets; ja/ko authorized historical TSV refs"
    result["base_summary_sha256"] = sha(base_path)
    result["limitations"] = [
        "Original manifests unchanged. ja/ko use historical MoE TSV reference text by explicit user request.",
        "Historical reference text comes from viv4 step20; only current S3A predictions are scored.",
        "S3A table's original scoring receipt and normalizer resource snapshot remain unavailable.",
        "Ten already verified corpus WER results reused unchanged; only ja/ko CPU scoring added.",
    ]
    for key in result["equal_dataset_means"]:
        result["equal_dataset_means"][key] = sum(r[key] for r in result["datasets"]) / 12
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
