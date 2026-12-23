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
"""Verify saved combined/per-dataset outputs, references and corpus score receipts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def detail(row):
    value = row["asr_detail"]
    return json.loads(value) if isinstance(value, str) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    catalog = json.loads((HERE / "catalog.json").read_text())
    terminal = json.loads((root / "terminal.json").read_text())
    assert terminal["submission_id"] == "short-audio-s3a-20261208" and terminal["status"] == "SUCCEEDED"
    assert terminal["model"] == catalog["model"]
    summary = json.loads((root / "replay/summary.json").read_text())
    assert summary["source_details_sha256"] == sha(root / "val_data_gen/0.jsonl")
    combined = {}
    for row in rows(root / "val_data_gen/0.jsonl"):
        key = row["asr_data_source"], str(detail(row)["extra_info"]["id"])
        assert key not in combined
        combined[key] = row
    expected_sources = {e["data_source"] for e in catalog["datasets"]}
    assert {p.parent.name for p in (root / "val_data_gen").glob("*/0.jsonl")} == expected_sources
    consumed, checks = set(), []
    for entry, result in zip(catalog["datasets"], summary["datasets"], strict=True):
        assert result["dataset"] == entry["Dataset"]
        locale, name, source = entry["Locale"], entry["Dataset"], entry["data_source"]
        original = root / "source" / locale / name / "test.jsonl"
        derived = root / "derived" / locale / (name + ".jsonl")
        assert sha(original) == entry["source_sha256"] and sha(derived) == entry["manifest_sha256"]
        original_rows = {str(r["UUID"]): r for r in rows(original)}
        derived_rows = {str(r["id"]): r for r in rows(derived)}
        path = root / "val_data_gen" / source / "0.jsonl"
        saved = rows(path)
        ids = [str(detail(r)["extra_info"]["id"]) for r in saved]
        assert len(ids) == len(set(ids)) == entry["recordings"]
        assert set(ids) == set(original_rows) == set(derived_rows)
        for row, uid in zip(saved, ids, strict=True):
            key = source, uid
            assert row == combined[key]
            ref, raw, info = derived_rows[uid], original_rows[uid], detail(row)
            assert row["gts"] == ref["text"] == (raw.get("DisplayTranscription") or raw["Transcription"])
            assert info["extra_info"]["entity_transcription"] == ref["entity_transcription"] == raw["Transcription"]
            assert info["audio_path"] == ref["audio_path"] and len(info["segment_outputs"]) == 1
            consumed.add(key)
        errors, units = sum(r["dter_n_err"] for r in saved), sum(r["dter_n_ref"] for r in saved)
        assert (errors, units) == (result["dter_errors"], result["dter_units"])
        assert abs(100 * errors / units - result["native_dter_percent"]) < 1e-10
        replay = root / "replay" / source
        cpu_count = 0
        if result["display_wer_percent"] is not None:
            receipt = json.loads((replay / "score_receipt.json").read_text())
            assert receipt["uuid_coverage_verified"] and receipt["recordings"] == len(ids)
            assert sha(replay / "UtteranceResults.json") == receipt["utterance_results_sha256"]
            assert sha(replay / "display.tsv") == receipt["fingerprint"]["tsv_sha256"]
            assert sha(replay / "stdout.txt") == receipt["stdout_sha256"]
            assert sha(replay / "stderr.txt") == receipt["stderr_sha256"]
            scored = json.loads((replay / "UtteranceResults.json").read_text())
            with (replay / "display.tsv").open() as stream:
                rows_tsv = list(csv.reader(stream, delimiter="\t"))
            scored_ids = [str(r["UtteranceId"]) for r in scored]
            assert len(scored_ids) == len(set(scored_ids)) == len(ids)
            assert set(scored_ids) == set(ids) == {r[0] for r in rows_tsv}
            assert abs(result["display_wer_percent"] - 100 * receipt["edits"] / receipt["reference_units"]) < 1e-10
            cpu_count = len(scored_ids)
        else:
            assert result["pending_reason"] and result["empty_lexical_references"] == len(ids)
        checks.append(dict(dataset=name, recordings=len(ids), native_dter_verified=True, cpu_wer_recordings=cpu_count))
    assert consumed == set(combined) and len(consumed) == 11798
    ter_root = root / "ter_replay"
    ter_audits = []
    if (ter_root / "summary.json").exists():
        ter_summary = json.loads((ter_root / "summary.json").read_text())
        assert ter_summary["details_sha256"] == sha(root / "val_data_gen/0.jsonl")
        assert ter_summary["submission_id"] == terminal["submission_id"]
        assert ter_summary["model"] == catalog["model"] and ter_summary["all_uuid_coverage_verified"]
        assert len(ter_summary["datasets"]) == 12
        assert sha(ter_root / "scorer_install_audit.json") == ter_summary["scorer_install_audit_sha256"]
        assert json.loads((ter_root / "scorer_install_audit.json").read_text())["all_files_match"]
        for entry, result in zip(catalog["datasets"], ter_summary["datasets"], strict=True):
            name, source = entry["Dataset"], entry["data_source"]
            assert result["dataset"] == name and result["manifest_sha256"] == entry["manifest_sha256"]
            path = ter_root / source
            with (path / "display_ref.tsv").open() as stream:
                inputs = list(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
            assert len(inputs) == entry["recordings"] and len({r[0] for r in inputs}) == len(inputs)
            for uid, hyp, ref in inputs:
                row = combined[source, uid]
                assert ref == row["gts"] and hyp == row["output"].replace("\n", " ")
            for mode in ("ter", "dter"):
                dest = path / mode
                receipt = json.loads((dest / "receipt.json").read_text())
                assert receipt["fingerprint"]["input_sha256"] == sha(path / "display_ref.tsv")
                assert receipt["fingerprint"]["details_sha256"] == ter_summary["details_sha256"]
                for filename, digest in receipt["artifacts"].items():
                    assert sha(dest / filename) == digest
                response = json.loads((dest / "TERResponse.json").read_text())
                expected_mode = "nondisfluency" if mode == "ter" else "disfluencytolerant"
                assert response["summary"]["metric_name"] == expected_mode and not response["summary"]["ter_tags"]
                command = json.loads((dest / "command.json").read_text())
                assert command == receipt["fingerprint"]["command"]
                assert command[command.index("--ter_type") + 1] == expected_mode
                details = response["sent_details"]
                assert len(details) == len(inputs) and {str(d["utt_id"]) for d in details} == {r[0] for r in inputs}
                edits = sum(d["ter_info"]["number_of_edits"] for d in details)
                units = sum(d["ter_info"]["number_of_tokens"] for d in details)
                assert (edits, units) == (result[mode]["edits"], result[mode]["tokens"])
                assert sha(dest / "TERResponse.json") == result[mode]["response_sha256"]
                if mode == "dter":
                    for d in details:
                        row = combined[source, str(d["utt_id"])]
                        assert (d["ter_info"]["number_of_edits"], d["ter_info"]["number_of_tokens"]) == (
                            row["dter_n_err"],
                            row["dter_n_ref"],
                        )
            ter_audits.append(dict(dataset=name, recordings=len(inputs), ter_verified=True, dter_each_uuid_exact=True))
    report = dict(
        submission_id=terminal["submission_id"],
        ray_status=terminal["status"],
        exact_dataset_count=len(checks),
        all_11798_uuid_and_original_derived_refs_verified=True,
        all_12_per_dataset_outputs_match_combined=True,
        native_dter_datasets=12,
        cpu_wer_datasets=sum(c["cpu_wer_recordings"] > 0 for c in checks),
        cpu_wer_recordings=sum(c["cpu_wer_recordings"] for c in checks),
        independent_ter_dter_audit=ter_audits,
        rows=checks,
        artifact_sha256={
            str(p.relative_to(root)): sha(p)
            for directory in (root / "val_data_gen", root / "replay", ter_root)
            for p in directory.rglob("*")
            if p.is_file()
        },
    )
    (root / "result_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("artifact_sha256", "rows")}))


if __name__ == "__main__":
    main()
