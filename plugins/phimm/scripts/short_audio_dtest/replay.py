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
"""Audit saved UUID coverage and score each complete corpus with SpeechInsight.

This consumes existing decoding only. Display WER and native DTER remain
separate metrics; the supplied historical table has no scorer receipt.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path

import blobfile as bf

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, required=True, help="Combined val_data_gen/0.jsonl")
    parser.add_argument("--terminal-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=HERE / "catalog.json")
    parser.add_argument("--submission-id", default="short-audio-s3a-20261208")
    args = parser.parse_args()
    from recipe.phimm.reward import asr_inhouse_measure as measure
    from recipe.phimm.reward.asr_response import get_hyp_text

    terminal = json.loads(args.terminal_proof.read_text())
    if terminal["submission_id"] != args.submission_id or terminal["status"] != "SUCCEEDED":
        raise ValueError("Exact requested evaluation must have terminal success")
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(args.catalog.read_text())
    generated = {}
    for line in args.details.read_text().splitlines():
        row = json.loads(line)
        detail = row["asr_detail"]
        detail = json.loads(detail) if isinstance(detail, str) else detail
        key = row["asr_data_source"], str(detail["extra_info"]["id"])
        if key in generated:
            raise ValueError(f"Duplicate generation: {key}")
        generated[key] = row, detail
    pack = measure.ensure_pack_dir(None)
    env = os.environ.copy()
    env.update(DOTNET_ROOT=str(measure._dotnet_dir(pack)), DOTNET_SYSTEM_GLOBALIZATION_INVARIANT="false")
    env["PATH"] = str(measure._dotnet_dir(pack)) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(measure._lib_path(pack)) + ":" + env.get("LD_LIBRARY_PATH", "")
    consumed, summary, corpora = set(), [], []
    details_sha = hashlib.sha256(args.details.read_bytes()).hexdigest()
    for entry in catalog["datasets"]:
        source = entry["data_source"]
        with bf.BlobFile(entry["manifest"], "rb") as stream:
            raw = stream.read()
        assert hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]
        refs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        out = args.output / source
        out.mkdir(exist_ok=True)
        tsv_rows, errors, units, empty_lexical = [], 0, 0, 0
        for ref in refs:
            key = source, str(ref["id"])
            if key not in generated:
                raise ValueError(f"Missing generation: {key}")
            row, detail = generated[key]
            assert row["gts"] == ref["text"]
            assert detail["extra_info"]["entity_transcription"] == ref["entity_transcription"]
            assert len(detail["segment_outputs"]) == len(ref["audio_path"]) == 1
            hyp = get_hyp_text(detail["segment_outputs"])
            lexical = ref["entity_transcription"]
            empty_lexical += not bool(lexical.strip())
            tsv_rows.append([ref["id"], measure._clean_hyp(hyp), measure._clean_ref(lexical)])
            errors += row["dter_n_err"]
            units += row["dter_n_ref"]
            consumed.add(key)
        assert len(refs) == entry["recordings"] and units > 0
        tsv = out / "display.tsv"
        with tsv.open("w", newline="") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(tsv_rows)
        corpora.append((entry, out, tsv, errors, units, empty_lexical))
    assert consumed == set(generated) and len(consumed) == catalog["recordings"]
    (args.output / "coverage.json").write_text(
        json.dumps(
            dict(
                all_uuid_coverage_verified=True,
                recordings=len(consumed),
                datasets=len(corpora),
                source_details_sha256=details_sha,
                rows=[
                    dict(
                        dataset=e["Dataset"],
                        recordings=e["recordings"],
                        empty_lexical=n,
                        manifest_sha256=e["manifest_sha256"],
                        dter_errors=err,
                        dter_units=units,
                    )
                    for e, _, _, err, units, n in corpora
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    for entry, out, tsv, errors, units, empty_lexical in corpora:
        source = entry["data_source"]
        wer_percent = ref_units = wer_edits = None
        reason = None
        cmd = [
            str(measure._metric_bin(pack)),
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
        fingerprint = dict(
            tsv_sha256=hashlib.sha256(tsv.read_bytes()).hexdigest(),
            binary_sha256=hashlib.sha256(measure._metric_bin(pack).read_bytes()).hexdigest(),
            command=cmd,
            protocol="raw-lexical-ref-display-reco-v2",
        )
        resource_receipt = args.output.parent / "wfst_receipt.json"
        fingerprint["wfst_receipt_sha256"] = (
            hashlib.sha256(resource_receipt.read_bytes()).hexdigest() if resource_receipt.exists() else None
        )
        receipt_path = out / "score_receipt.json"
        if empty_lexical:
            reason = (
                f"Pending: {empty_lexical}/{entry['recordings']} original lexical Transcription empty; "
                "full dataset retained"
            )
        else:
            try:
                if receipt_path.exists() and json.loads(receipt_path.read_text())["fingerprint"] == fingerprint:
                    receipt = json.loads(receipt_path.read_text())
                else:
                    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                    (out / "stdout.txt").write_text(result.stdout)
                    (out / "stderr.txt").write_text(result.stderr)
                    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
                    if result.returncode or re.search(
                        r"normalize fail|does not exist|not found|unhandled exception",
                        result.stdout + result.stderr,
                        re.I,
                    ):
                        raise ValueError(f"SpeechInsight failed validation; inspect {out / 'stderr.txt'}")
                    lines = [
                        line
                        for line in result.stdout.splitlines()
                        if "wer\t" in line and "#TxWords\t" in line and "#edits\t" in line
                    ]
                    if len(lines) != 1:
                        raise ValueError("Expected one SpeechInsight corpus WER summary")

                    def count(label, summary_line=lines[0]):
                        value = re.search(re.escape(label) + r"\t([^\t\r\n]+)", summary_line).group(1)
                        digits = "".join(str(unicodedata.digit(c)) for c in value if c.isdecimal())
                        if not digits:
                            raise ValueError(f"No integer count for {label}")
                        return int(digits)

                    edits, words = count("#edits"), count("#TxWords")
                    assert words > 0
                    receipt = dict(
                        fingerprint=fingerprint,
                        edits=edits,
                        reference_units=words,
                        display_wer_percent=100 * edits / words,
                        stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
                        stderr_sha256=hashlib.sha256(result.stderr.encode()).hexdigest(),
                    )
                    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
                assert hashlib.sha256((out / "stdout.txt").read_bytes()).hexdigest() == receipt["stdout_sha256"]
                assert hashlib.sha256((out / "stderr.txt").read_bytes()).hexdigest() == receipt["stderr_sha256"]
                scored_rows = json.loads((out / "UtteranceResults.json").read_text())
                scored_ids = [str(row["UtteranceId"]) for row in scored_rows]
                with tsv.open() as stream:
                    expected_ids = {row[0] for row in csv.reader(stream, delimiter="\t")}
                if len(scored_ids) != len(set(scored_ids)) or set(scored_ids) != expected_ids:
                    raise ValueError("SpeechInsight utterance UUID coverage mismatch")
                receipt["uuid_coverage_verified"] = True
                receipt["recordings"] = len(scored_ids)
                receipt["utterance_results_sha256"] = hashlib.sha256(
                    (out / "UtteranceResults.json").read_bytes()
                ).hexdigest()
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
                wer_percent, ref_units, wer_edits = (
                    receipt["display_wer_percent"],
                    receipt["reference_units"],
                    receipt["edits"],
                )
            except (ValueError, AssertionError, subprocess.TimeoutExpired) as exc:
                reason = "Pending: " + str(exc)
        summary.append(
            dict(
                locale=entry["Locale"],
                dataset=entry["Dataset"],
                recordings=entry["recordings"],
                reference_percent=float(entry["2611s3a"]),
                display_wer_percent=wer_percent,
                display_wer_edits=wer_edits,
                display_wer_status="Verified" if wer_percent is not None else "Pending",
                speechinsight_uuid_coverage_verified=wer_percent is not None,
                pending_reason=reason,
                empty_lexical_references=empty_lexical,
                display_wer_reference_units=ref_units,
                native_dter_percent=errors / units * 100,
                dter_errors=errors,
                dter_units=units,
                display_wer_delta_pp=wer_percent - float(entry["2611s3a"]) if wer_percent is not None else None,
                tsv_sha256=hashlib.sha256(tsv.read_bytes()).hexdigest(),
                manifest_sha256=entry["manifest_sha256"],
                scoring_output=str(out),
            )
        )
        print(json.dumps(summary[-1]), flush=True)
    assert consumed == set(generated) and len(consumed) == catalog["recordings"]
    report = dict(
        model=catalog["model"],
        submission_id=terminal["submission_id"],
        all_uuid_coverage_verified=True,
        native_dter_is_supplementary=True,
        speechinsight_version=measure.SPEECHINSIGHT_VERSION,
        source_details_sha256=details_sha,
        datasets=summary,
        equal_dataset_means={
            key: sum(r[key] for r in summary) / len(summary) if all(r[key] is not None for r in summary) else None
            for key in ("reference_percent", "display_wer_percent", "native_dter_percent")
        },
        limitations=[
            catalog["reference_note"],
            "Historical scorer/decoding receipt unavailable; WER and DTER are separate.",
            "Display WER -d uses the selected catalog's Transcription/entity_transcription; "
            "authorized MoE ja/ko Display references are versioned, not recovered lexical annotations.",
        ],
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "comparison.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
