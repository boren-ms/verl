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
"""Publish versioned ja/ko JSONL using the audited MoE ShortAudio TSV references."""

import argparse
import copy
import csv
import hashlib
import json
import re
from pathlib import Path

import yaml
from prepare import CONFIG, HERE, LANGUAGES, immutable_write

ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/short_audio_dtest_20261208_moe_refs_v2"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def normalized(value):
    return re.sub(r"\s+", " ", value).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--historical-artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    original = json.loads((HERE / "catalog.json").read_text())
    catalog = copy.deepcopy(original)
    assert len(catalog["datasets"]) == 12 and catalog["recordings"] == 11798
    artifacts = json.loads((args.historical_artifacts / "input_artifact_receipts.json").read_text())
    receipt = dict(version="moe_refs_v2", datasets=[], recordings=11798, changed_recordings=2052)
    outputs = {}
    for entry, old_entry in zip(catalog["datasets"], original["datasets"], strict=True):
        locale, name = entry["Locale"], entry["Dataset"]
        source_raw = (args.cache_dir / "source" / locale / name / "test.jsonl").read_bytes()
        derived_raw = (args.cache_dir / "derived" / locale / (name + ".jsonl")).read_bytes()
        assert sha(source_raw) == entry["source_sha256"]
        assert sha(derived_raw) == entry["manifest_sha256"]
        if locale not in ("ja-JP", "ko-KR"):
            assert entry == old_entry
            continue
        artifact = next(a for a in artifacts if Path(a["local_file"]).name == f"{locale}_input.tsv")
        tsv = (args.historical_artifacts / f"{locale}_input.tsv").read_bytes()
        assert sha(tsv) == artifact["sha256"] and len(tsv) == artifact["bytes"]
        records = list(csv.reader(tsv.decode().splitlines(), delimiter="\t"))
        assert all(len(r) == 3 and r[2].strip() for r in records)
        refs = {r[0]: r[2] for r in records}
        sources = [json.loads(line) for line in source_raw.splitlines()]
        derived = [json.loads(line) for line in derived_raw.splitlines()]
        assert len(refs) == len(records) == len(sources) == len(derived) == entry["recordings"]
        assert set(refs) == {r["UUID"] for r in sources} == {r["id"] for r in derived}
        source_uri = f"{ROOT}/source/{locale}/{name}/test.jsonl"
        for row in sources:
            assert not row["Transcription"].strip()
            assert normalized(row["DisplayTranscription"]) == normalized(refs[row["UUID"]])
            row["Transcription"] = refs[row["UUID"]]
        for row in derived:
            assert not row["entity_transcription"].strip()
            assert normalized(row["text"]) == normalized(refs[row["id"]])
            row["entity_transcription"] = refs[row["id"]]
            row["source_manifest"] = source_uri
        new_source, new_derived = jsonl(sources), jsonl(derived)
        # Assert field-by-field scope, including unchanged UUID/order/audio/Display text.
        for old, new in zip(map(json.loads, source_raw.splitlines()), sources, strict=True):
            assert {k: v for k, v in old.items() if k != "Transcription"} == {
                k: v for k, v in new.items() if k != "Transcription"
            }
        for old, new in zip(map(json.loads, derived_raw.splitlines()), derived, strict=True):
            assert {k: v for k, v in old.items() if k not in ("entity_transcription", "source_manifest")} == {
                k: v for k, v in new.items() if k not in ("entity_transcription", "source_manifest")
            }
        uri = f"{ROOT}/derived/{locale}/{name}.jsonl"
        provenance = dict(
            source_uri=artifact["source"],
            tsv_sha256=artifact["sha256"],
            reference_column=2,
            reference_type="MoE historical Display reference; not recovered lexical annotation",
            original_source_manifest=old_entry["source_manifest"],
            original_source_sha256=old_entry["source_sha256"],
            original_manifest=old_entry["manifest"],
            original_manifest_sha256=old_entry["manifest_sha256"],
            authorization="User requested MoE ShortAudio references and dataset JSONL update, 2026-12-08",
        )
        entry.update(
            source_manifest=source_uri,
            manifest=uri,
            source_sha256=sha(new_source),
            manifest_sha256=sha(new_derived),
            empty_lexical_references=0,
            reference_provenance=provenance,
        )
        outputs[source_uri] = new_source
        outputs[uri] = new_derived
        receipt["datasets"].append(copy.deepcopy(entry))
    assert len(receipt["datasets"]) == 2
    assert sum(e["recordings"] for e in receipt["datasets"]) == receipt["changed_recordings"]
    catalog["reference_note"] = "2611s3a reference column only; 12-set mean=8.6616667%."
    for entry in catalog["datasets"]:
        entry.pop("2611-s2-shadow", None)
    catalog["data_revision"] = dict(
        version="moe_refs_v2",
        changed_locales=["ja-JP", "ko-KR"],
        original_catalog_sha256=sha((HERE / "catalog.json").read_bytes()),
        historical_gpu_submission="short-audio-s3a-20261208 (used original v1 manifests)",
        note="Only ja/ko Transcription/entity_transcription and source provenance changed; ten datasets reused.",
    )
    catalog_raw = encoded(catalog)
    outputs[f"{ROOT}/catalog.json"] = catalog_raw
    outputs[f"{ROOT}/reference_update_receipt.json"] = encoded(receipt)
    for uri, raw in outputs.items():
        target = args.output / uri.removeprefix(ROOT + "/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert target.read_bytes() == raw, target
        else:
            target.write_bytes(raw)
        if args.publish:
            immutable_write(uri, raw)
    (HERE / "catalog_moe_refs_v2.json").write_bytes(catalog_raw)
    compact = copy.deepcopy(catalog)
    specs = []
    preset = dict(
        defaults=["eval_base", "/data/val_data/inhouse/short_audio@_short_audio", "_self_"],
        actor_rollout_ref=dict(model=dict(path=catalog["model"], lora_rank=0)),
        data=dict(max_audio_dur=30, max_prompt_length=2048, dataloader_num_workers=0, val_data=["${_short_audio}"]),
        asr=dict(context_aware=dict(enable=False)),
        rewards="${_short_rewards}",
        _short_rewards={},
        reward_map="${_short_reward_map}",
        _short_reward_map={},
        trainer=dict(
            experiment_name="short_audio_s3a_moe_refs_v2",
            nnodes=1,
            n_gpus_per_node=8,
            resume_mode="disable",
            val_only=True,
        ),
    )
    for entry in compact["datasets"]:
        old_source = entry["data_source"]
        locale = entry["Locale"].lower().replace("-", "_")
        source = f"short_{locale}"
        if entry["Dataset"].endswith("longtail_sil"):
            source += "_sil"
        entry.update(data_source=source, original_data_source=old_source)
        language = LANGUAGES[entry["Locale"].split("-")[0]]
        task = dict(style="display", language=language, lang_hint=True, locale=entry["Locale"])
        # Only zh-TW uses a distinct MoE target label (Taiwanese).
        if entry["Locale"] == "zh-TW":
            task["output_locale"] = "zh-TW"
        specs.append(
            dict(
                dataset_name="jsonl",
                jsonl_paths=entry["manifest"],
                add_task_info=task,
                post_process=dict(
                    add_field=dict(fields=dict(data_source=source)),
                    verl_format=dict(prompt_key="prompt", extra_keys=["entity_transcription"]),
                ),
            )
        )
        preset["_short_rewards"][locale] = dict(
            path="recipe/phimm/reward/asr_inhouse_measure.py",
            name="eval_score",
            reward_kwargs=dict(locale=entry["Locale"].lower(), compute_eer=False),
        )
        preset["_short_reward_map"][source] = locale
    assert len(preset["_short_reward_map"]) == len(specs) == 12
    compact["configuration_note"] = "Compact source names; immutable v2 JSONL and historical catalogs unchanged."
    (HERE / "catalog_compact.json").write_bytes(encoded(compact))
    for target, payload, package in (
        (CONFIG / "data/val_data/inhouse/short_audio.yaml", specs, "data.val_data"),
        (CONFIG / "v2611_dev/eval/eval_short_audio.yaml", preset, "_global_"),
    ):
        target.write_text(
            f"# @package {package}\n# Generated by short_audio_dtest/update_moe_refs.py.\n"
            + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        )
    print(json.dumps(dict(published=args.publish, files=len(outputs), recordings_updated=2052, root=ROOT)))


if __name__ == "__main__":
    main()
