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
"""Exercise MoE's actual ShortAudio converter against the versioned JSONL.

No decoding or scoring is performed. Keep the MoE source snapshot and compare
its TSV fields with the saved, independently verified scoring inputs.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import shlex
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tsv_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    assert all(len(row) == 3 for row in rows)
    assert len({row[0] for row in rows}) == len(rows)
    return {row[0]: row for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--moe-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.moe_root / "scripts/audio_eval/run_SI_local.py"
    snapshot = args.output / "run_SI_local.py"
    if snapshot.exists():
        assert snapshot.read_bytes() == source.read_bytes()
    else:
        snapshot.write_bytes(source.read_bytes())
    moe = load_module("moe_shortaudio_local", snapshot)
    response = load_module("shortaudio_response", HERE / "../../src/recipe/phimm/reward/asr_response.py")
    catalog = json.loads((HERE / "catalog_moe_refs_v2.json").read_text())
    generated = {}
    for line in (args.cache_dir / "val_data_gen/0.jsonl").read_text().splitlines():
        item = json.loads(line)
        detail = item["asr_detail"]
        if isinstance(detail, str):
            detail = json.loads(detail)
        key = item["asr_data_source"], str(detail["extra_info"]["id"])
        assert key not in generated
        generated[key] = response.get_hyp_text(detail["segment_outputs"])
    assert len(generated) == catalog["recordings"] == 11798
    audit = dict(moe_source_sha256=sha(snapshot), source_file=str(source), datasets=[], scores_recomputed=False)
    for entry in catalog["datasets"]:
        locale, name, key = entry["Locale"], entry["Dataset"], entry["data_source"]
        revised = locale in ("ja-JP", "ko-KR")
        base = args.cache_dir / "dataset_moe_refs_v2" if revised else args.cache_dir
        source_jsonl = base / "source" / locale / name / "test.jsonl"
        assert sha(source_jsonl) == entry["source_sha256"]
        sources = [json.loads(line) for line in source_jsonl.read_text().splitlines()]
        out = args.output / key
        out.mkdir(exist_ok=True)
        generation = out / f"generate_{name}.txt"
        records = [dict(audio_ids=[row["UUID"]], generated_texts=[generated[key, row["UUID"]]]) for row in sources]
        # MoE's generation format ends with an aggregate record, excluded by data[:-1].
        generation.write_text(json.dumps(records + [dict(final_score="saved S3A decoding")], ensure_ascii=False))
        emitted, emitted_locale = moe.result2tsv(generation, source_jsonl, "wer")
        actual = tsv_rows(emitted)
        scored_path = args.cache_dir / ("replay_moe_ref_v4" if revised else "replay") / key / "display.tsv"
        scored = tsv_rows(scored_path)
        assert actual.keys() == scored.keys() and len(actual) == entry["recordings"]
        for row in sources:
            assert actual[row["UUID"]][2] == row["Transcription"]
        differences = [uid for uid in actual if actual[uid] != scored[uid]]
        display_audits = {}
        for metric in ("ter", "disfluencytolerant_ter"):
            display_tsv, _ = moe.result2tsv(generation, source_jsonl, metric)
            display_rows = tsv_rows(display_tsv)
            saved_display = args.cache_dir / "ter_replay" / key / "display_ref.tsv"
            saved_rows = tsv_rows(saved_display)
            assert display_rows.keys() == actual.keys() == saved_rows.keys()
            for row in sources:
                assert display_rows[row["UUID"]][2] == row["DisplayTranscription"]
            display_audits[metric] = dict(
                moe_tsv_sha256=sha(display_tsv),
                scored_tsv_sha256=sha(saved_display),
                exact_field_differences=sum(display_rows[uid] != saved_rows[uid] for uid in display_rows),
            )
        # Keep differences explicit; never claim existing scores used a different input.
        audit["datasets"].append(
            dict(
                dataset=name,
                recordings=len(actual),
                source_sha256=sha(source_jsonl),
                moe_tsv_sha256=sha(emitted),
                scored_tsv_sha256=sha(scored_path),
                exact_field_differences=len(differences),
                differing_uuid=differences,
                locale=emitted_locale,
                display_metrics=display_audits,
            )
        )
    commands = {}

    def capture(cmd, **kwargs):
        commands[metric] = shlex.split(cmd) if isinstance(cmd, str) else cmd
        raise InterruptedError("Captured command only; scorer not executed")

    for metric in ("wer", "ter", "disfluencytolerant_ter"):
        with patch.object(moe.subprocess, "run", capture):
            try:
                moe.submit_SI("input.tsv", [], metric=metric, locale="ja-JP", output="metrics")
            except InterruptedError:
                pass
    assert commands["wer"][1:] == [
        "-d",
        "-t",
        "input.tsv",
        "-o",
        "metrics",
        "-l",
        "ja-jp",
        "--idcol",
        "0",
        "--recocol",
        "1",
        "--transcol",
        "2",
    ]
    assert commands["ter"][-1] == "nondisfluency"
    assert commands["disfluencytolerant_ter"][-1] == "disfluencytolerant"
    audit["commands"] = commands
    audit["exact_field_differences"] = sum(e["exact_field_differences"] for e in audit["datasets"])
    audit["display_metric_field_differences"] = sum(
        mode["exact_field_differences"] for e in audit["datasets"] for mode in e["display_metrics"].values()
    )
    audit["recordings"] = sum(e["recordings"] for e in audit["datasets"])
    (args.output / "protocol_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(dict(recordings=audit["recordings"], exact_field_differences=audit["exact_field_differences"])))


if __name__ == "__main__":
    main()
