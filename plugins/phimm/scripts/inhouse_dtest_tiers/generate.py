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
"""Resolve the supplied reference tables against MoE, then write four Tier presets.

No model execution. The persisted catalog makes subsequent preparation independent
of the MoE checkout. Dataset names and reference percentages are never guessed.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "src/recipe/phimm/config"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/dtest_tiers_20261203_v1"
REFERENCE_ROOT = "az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605"
SEGMENT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/InhouseASR_2605_seg_presegment"
MODEL = (
    "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/"
    "fast-llm-2611-qwen3-5-9b-s2-vi-vn-it-it-flashenc-s2init-sft-only-contlora-"
    "mtpunfrozen-adapterfrozen-40steps-bv-notxt-lid/40_merged/qwen_hf/"
)


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def slug(value):
    return re.sub("[^a-z0-9]+", "_", value.lower()).strip("_")


def build_catalog(moe):
    import pycountry

    from recipe.phimm.utils.languages import LANG_CODE_TO_NAME

    batches_path = moe / "scripts/audio_eval/manifests/2611_asr_eval_batches.tsv"
    batches = rows(batches_path)
    datasets, references = {}, []
    for metric in ("ter", "eer"):
        for row in rows(HERE / f"reference_{metric}.tsv"):
            row = {**row, "metric": metric, "percent": float(row["2611-stage3-v2"])}
            references.append(row)
            if row["Dataset"].lower() == "average":
                continue
            matches = [
                b
                for b in batches
                if b["locale"] == row["Locale"]
                and row["Dataset"].casefold() in (b["dataset"].casefold(), b["prepared_dataset"].casefold())
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected unique MoE source: {row}; got {len(matches)}")
            b = matches[0]
            key = (row["Tier"], row["Locale"], b["prepared_dataset"])
            if key not in datasets:
                code = b["language"]
                language = LANG_CODE_TO_NAME.get(code)
                if language is None:
                    language = pycountry.languages.get(alpha_2=code) or pycountry.languages.get(alpha_3=code)
                    if language is None:
                        raise ValueError(f"Unknown language: {code}")
                    language = language.name
                source = slug(row["Locale"]) + "__" + slug(b["prepared_dataset"])
                ref_root = REFERENCE_ROOT + "/" + b["data_locale"]
                # Entity domain sets use the established 40s clips. Other sets
                # use the existing 30s version. Preparation verifies every path.
                entity = "_entity_" in b["prepared_dataset"].lower()
                seg_root = SEGMENT_ROOT if entity else SEGMENT_ROOT + "_30s"
                datasets[key] = dict(
                    tier=row["Tier"],
                    locale=row["Locale"],
                    data_locale=b["data_locale"],
                    language=language,
                    domain=b["prepared_dataset"],
                    data_source=source,
                    reference_root=ref_root,
                    txflow_id=b["txflow_id"],
                    estimated_corp_reference_bytes=int(b["estimated_jsonl_bytes"]),
                    reference_manifest=f"{ref_root}/{b['prepared_dataset']}/test.jsonl",
                    source_manifest=f"{seg_root}/{b['data_locale']}/{b['prepared_dataset']}/test.jsonl",
                    manifest=f"{OUTPUT_ROOT}/{row['Tier'].lower()}/{row['Locale']}/{b['prepared_dataset']}.jsonl",
                    metrics=[],
                    reference_percent={},
                    reference_labels={},
                )
            entry = datasets[key]
            if metric in entry["reference_percent"]:
                raise ValueError(f"Duplicate reference row: {row}")
            entry["metrics"].append(metric)
            entry["reference_percent"][metric] = row["percent"]
            entry["reference_labels"][metric] = row["Dataset"]
    paths = [batches_path, HERE / "reference_ter.tsv", HERE / "reference_eer.tsv"]
    return dict(
        model=MODEL,
        prompt_style="display",
        context_enable=False,
        reference_model="2611-stage3-v2",
        primary_aggregation="equal_dataset_mean_per_locale_and_suite",
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        datasets=list(datasets.values()),
        references=references,
    )


def write_configs(catalog, selected_tier=None):
    extras = [
        "audio_path",
        "parent_audio_path",
        "entity_transcription",
        "n_segments",
        "reference_scope",
        "source_manifest",
        "reference_manifest",
        "locale",
        "data_locale",
        "tier",
        "suites",
    ]
    for tier in range(1, 5):
        if selected_tier is not None and selected_tier != f"Tier{tier}":
            continue
        name = f"tier{tier}_dtest"
        datasets = [d for d in catalog["datasets"] if d["tier"] == f"Tier{tier}"]
        specs, rewards, routing, suites = [], {}, {}, {"ter": {}, "eer": {}}
        for d in datasets:
            specs.append(
                dict(
                    dataset_name="jsonl",
                    jsonl_paths=d["manifest"],
                    add_task_info=dict(
                        style="display",
                        language=d["language"],
                        lang_hint=True,
                        locale=d["data_locale"],
                        output_locale=d["data_locale"],
                    ),
                    post_process=dict(
                        add_field=dict(
                            fields=dict(
                                data_source=d["data_source"],
                                language=d["language"],
                            )
                        ),
                        verl_format=dict(prompt_key="prompt", extra_keys=extras),
                    ),
                )
            )
            # MoE's run_SI_local reads the dataset's locale. Serbian source
            # sr-RS and TER's documented ha-NE -> ha-NG alias are explicit.
            metric_locale = d.get("scoring_locale", d["data_locale"]).lower()
            if metric_locale == "ha-ne":
                metric_locale = "ha-ng"
            reward = slug(metric_locale) + ("_entity" if "eer" in d["metrics"] else "_ter")
            kw = dict(locale=metric_locale, compute_eer="eer" in d["metrics"])
            if kw["compute_eer"]:
                kw.update(strict_eer=True, eer_reference="display", eer_mode="nondisfluency")
            rewards[reward] = dict(
                path="recipe/phimm/reward/asr_inhouse_measure.py", name="eval_score", reward_kwargs=kw
            )
            routing[d["data_source"]] = reward
            for metric in d["metrics"]:
                suites[metric].setdefault(d["locale"], []).append(d["data_source"])
        config = dict(
            defaults=["eval_base", f"/data/val_data/inhouse/{name}@_entity", "_self_"],
            actor_rollout_ref=dict(model=dict(path=MODEL, lora_rank=0)),
            data=dict(max_audio_dur=60, max_prompt_length=2048, dataloader_num_workers=0, val_data=["${_entity}"]),
            asr=dict(context_aware=dict(enable=False)),
            rewards="${_inhouse_rewards}",
            _inhouse_rewards=rewards,
            reward_map="${_inhouse_reward_map}",
            _inhouse_reward_map=routing,
            _inhouse_suites=suites,
            trainer=dict(experiment_name=f"eval_{name}", nnodes=2, n_gpus_per_node=8, resume_mode="disable"),
        )
        for path, data, package in (
            (CONFIG / f"data/val_data/inhouse/{name}.yaml", specs, "data.val_data"),
            (CONFIG / f"v2611_dev/eval/eval_{name}.yaml", config, "_global_"),
        ):
            path.write_text(
                f"# @package {package}\n# Generated from inhouse_dtest_tiers/catalog.json; see tiers_dtest.md.\n"
                + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moe-root", type=Path)
    parser.add_argument("--inventory", type=Path, help="Use validated source-row locales for scoring")
    parser.add_argument("--tier", choices=[f"Tier{i}" for i in range(1, 5)])
    args = parser.parse_args()
    catalog_path = HERE / "catalog.json"
    if args.moe_root:
        catalog = build_catalog(args.moe_root)
        catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    else:
        catalog = json.loads(catalog_path.read_text())
    if args.inventory:
        raw = args.inventory.read_bytes()
        inventory = json.loads(raw)
        indexed = {d["data_source"]: d for d in inventory["datasets"]}
        if set(indexed) != {d["data_source"] for d in catalog["datasets"]}:
            raise ValueError("Preparation inventory must contain every selected dataset")
        for dataset in catalog["datasets"]:
            if args.tier is not None and dataset["tier"] != args.tier:
                continue
            receipt = indexed[dataset["data_source"]]
            if receipt["status"] != "PUBLISHED_VERIFIED" or receipt["published_sha256"] != receipt["sha256"]:
                raise ValueError(f"Manifest not ready: {dataset['data_source']}")
            dataset["scoring_locale"] = receipt["source_locale"]
            dataset["manifest_sha256"] = receipt["sha256"]
            dataset["parents"] = receipt["parents"]
            dataset["segments"] = receipt["segments"]
            dataset["source_sha256"] = {
                key: receipt[key]["sha256"] for key in ("reference_manifest", "source_manifest")
            }
        catalog["preparation_inventory_sha256"] = hashlib.sha256(raw).hexdigest()
        catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    write_configs(catalog, args.tier)
    for tier in range(1, 5):
        ds = [d for d in catalog["datasets"] if d["tier"] == f"Tier{tier}"]
        print(
            f"Tier{tier}: {len(ds)} unique datasets; "
            f"TER {sum('ter' in d['metrics'] for d in ds)}, EER {sum('eer' in d['metrics'] for d in ds)}"
        )


if __name__ == "__main__":
    main()
