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
"""Replay MoE's two TER CLI modes on the existing, complete ShortAudio outputs."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--terminal-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=HERE / "catalog.json")
    parser.add_argument("--submission-id", default="short-audio-s3a-20261208")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument(
        "--exclude-dataset", action="append", default=[], help="Exact data_source owned by another replay"
    )
    args = parser.parse_args()
    code_sha = sha(Path(__file__))
    from recipe.phimm.reward import asr_inhouse_measure as measure
    from recipe.phimm.reward.asr_response import get_hyp_text

    terminal = json.loads(args.terminal_proof.read_text())
    assert terminal["submission_id"] == args.submission_id and terminal["status"] == "SUCCEEDED"
    catalog = json.loads(args.catalog.read_text())
    generated = {}
    for line in args.details.read_text().splitlines():
        row = json.loads(line)
        detail = row["asr_detail"]
        detail = json.loads(detail) if isinstance(detail, str) else detail
        key = row["asr_data_source"], str(detail["extra_info"]["id"])
        assert key not in generated
        generated[key] = row, detail
    pack = measure.ensure_pack_dir(None)
    target = pack / "ter_python_2_22_1"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target) + os.pathsep + env.get("PYTHONPATH", "")
    args.output.mkdir(parents=True, exist_ok=True)
    wheel = pack / "speechinsight_tools_latest" / measure.TOOLS_MANIFEST["ter"]["wheel"]
    with zipfile.ZipFile(wheel) as archive:
        installed = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if not name.endswith("/") and name.startswith(("dfmetrics/", "getdfmetrics"))
        }
    assert installed and all(
        (target / name).is_file() and sha(target / name) == digest for name, digest in installed.items()
    )
    (args.output / "scorer_install_audit.json").write_text(
        json.dumps(dict(wheel_sha256=sha(wheel), all_files_match=True, files=installed), indent=2) + "\n"
    )
    consumed, corpora = set(), []
    # Validate the entire suite before starting either scorer.
    for entry in catalog["datasets"]:
        with bf.BlobFile(entry["manifest"], "rb") as stream:
            raw = stream.read()
        assert hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]
        refs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        out = args.output / entry["data_source"]
        out.mkdir(exist_ok=True)
        rows, native_edits, native_tokens = [], 0, 0
        for ref in refs:
            key = entry["data_source"], str(ref["id"])
            row, detail = generated[key]
            assert row["gts"] == ref["text"]
            assert detail["extra_info"]["entity_transcription"] == ref["entity_transcription"]
            assert len(detail["segment_outputs"]) == len(ref["audio_path"]) == 1
            # MoE result2tsv replaces newlines with spaces; preserve all other text.
            hyp = get_hyp_text(detail["segment_outputs"]).replace("\n", " ")
            values = [str(ref["id"]), hyp, ref["text"]]
            assert all("\t" not in v and "\n" not in v and "\r" not in v for v in values)
            rows.append(values)
            native_edits += row["dter_n_err"]
            native_tokens += row["dter_n_ref"]
            consumed.add(key)
        assert len(rows) == entry["recordings"]
        tsv = out / "display_ref.tsv"
        with tsv.open("w", newline="") as stream:
            csv.writer(stream, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n").writerows(rows)
        corpora.append((entry, out, tsv, {r[0] for r in rows}, native_edits, native_tokens))
    assert consumed == set(generated) and len(consumed) == 11798

    def score_corpus(corpus):
        entry, out, tsv, ids, native_edits, native_tokens = corpus
        measured = {}
        for mode, name in (("nondisfluency", "ter"), ("disfluencytolerant", "dter")):
            dest = out / name
            dest.mkdir(exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "getdfmetrics",
                "ter",
                "-i",
                str(tsv.resolve()),
                "-o",
                str(dest.resolve()),
                "--locale",
                entry["reference_locale"],
                "--utt_id_idx",
                "0",
                "--disp_trans_idx",
                "2",
                "--disp_reco_idx",
                "1",
                "--ter_type",
                mode,
            ]
            fingerprint = dict(
                command=cmd,
                input_sha256=sha(tsv),
                details_sha256=sha(args.details),
                ter_wheel_sha256=measure.TOOLS_MANIFEST["ter"]["sha256"],
                getmetrics_sha256=sha(measure._metric_bin(pack)),
                protocol="MoE-display-ref-display-hyp-default-options-v1",
            )
            receipt_path = dest / "receipt.json"
            response_path = dest / "TERResponse.json"
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                assert receipt["fingerprint"] == fingerprint, "Refuse changed cached scorer inputs"
                for filename, digest in receipt["artifacts"].items():
                    assert sha(dest / filename) == digest
            else:
                process = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
                (dest / "stdout.txt").write_text(process.stdout)
                (dest / "stderr.txt").write_text(process.stderr)
                (dest / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
                assert process.returncode == 0, f"Scorer failed: {dest}"
                receipt = None
            response = json.loads(response_path.read_text())
            summary, details = response["summary"], response["sent_details"]
            assert summary["metric_name"] == mode and summary["number_of_data_points"] == len(ids)
            assert summary["ter_tags"] == []
            assert len(details) == len(ids) and {str(d["utt_id"]) for d in details} == ids
            info = summary["ter_info"]
            edits, tokens = info["number_of_edits"], info["number_of_tokens"]
            assert tokens > 0 and edits >= 0
            assert edits == sum(d["ter_info"]["number_of_edits"] for d in details)
            assert tokens == sum(d["ter_info"]["number_of_tokens"] for d in details)
            measured[name] = dict(
                edits=edits,
                tokens=tokens,
                percent=100 * edits / tokens,
                categories=summary["ter_category_info"]["ter_categories"],
                uuid_coverage_verified=True,
                response_sha256=sha(response_path),
            )
            if receipt is None:
                receipt = dict(
                    fingerprint=fingerprint,
                    artifacts={
                        f: sha(dest / f) for f in ("TERResponse.json", "stdout.txt", "stderr.txt", "command.json")
                    },
                    result=measured[name],
                )
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        assert (measured["dter"]["edits"], measured["dter"]["tokens"]) == (native_edits, native_tokens), (
            entry["Dataset"],
            "Corpus CLI and native per-utterance DTER disagree",
            measured["dter"],
            native_edits,
            native_tokens,
        )
        reference = float(entry["2611s3a"])
        result = dict(
            dataset=entry["Dataset"],
            locale=entry["Locale"],
            recordings=entry["recordings"],
            manifest_sha256=entry["manifest_sha256"],
            reference_percent=reference,
            native_dter_exact_match=True,
            **measured,
            ter_delta_pp=measured["ter"]["percent"] - reference,
            dter_delta_pp=measured["dter"]["percent"] - reference,
            ter_matches_reference_2dp=f"{measured['ter']['percent']:.2f}" == f"{reference:.2f}",
            dter_matches_reference_2dp=f"{measured['dter']['percent']:.2f}" == f"{reference:.2f}",
        )
        print(json.dumps(result), flush=True)
        return result

    assert set(args.exclude_dataset) <= {entry["data_source"] for entry in catalog["datasets"]}
    selected = [c for c in corpora if c[0]["data_source"] not in args.exclude_dataset]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(score_corpus, selected))
    summary = dict(
        submission_id=terminal["submission_id"],
        model=catalog["model"],
        datasets=results,
        all_uuid_coverage_verified=True,
        recordings=len(consumed),
        scored_dataset_count=len(results),
        scored_recording_count=sum(r["recordings"] for r in results),
        details_sha256=sha(args.details),
        ter_version=measure.TER_VERSION,
        source_script_sha256=code_sha,
        scorer_install_audit_sha256=sha(args.output / "scorer_install_audit.json"),
        protocol="Exact MoE run_SI_local.py CLI; DisplayTranscription refs; default TER options",
        reference_metric_unconfirmed=True,
    )
    name = "partial_summary.json" if args.exclude_dataset else "summary.json"
    (args.output / name).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
