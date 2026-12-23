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
"""Guard exact reference membership and explicit multilingual scorer routing."""

import importlib.util
import json
from pathlib import Path

import yaml

from recipe.phimm.data import inhouse_dtest_enus

CONFIG = Path(inhouse_dtest_enus.__file__).parent.parent / "config"
CATALOG = CONFIG.parents[3] / "scripts/inhouse_dtest_tiers/catalog.json"


def test_tiers_preserve_each_reference_row_and_decode_union_once():
    catalog = json.loads(CATALOG.read_text())
    expected = [(45, 44, 73), (48, 48, 80), (59, 22, 65), (58, 3, 58)]
    for tier, (ter, eer, union) in enumerate(expected, 1):
        datasets = [d for d in catalog["datasets"] if d["tier"] == f"Tier{tier}"]
        assert (
            sum("ter" in d["metrics"] for d in datasets),
            sum("eer" in d["metrics"] for d in datasets),
            len(datasets),
        ) == (ter, eer, union)
        for metric in ("ter", "eer"):
            refs = [
                r
                for r in catalog["references"]
                if r["Tier"] == f"Tier{tier}" and r["metric"] == metric and r["Dataset"].lower() != "average"
            ]
            assert {(r["Locale"], r["Dataset"]) for r in refs} == {
                (d["locale"], d["reference_labels"][metric]) for d in datasets if metric in d["metrics"]
            }
        config = yaml.safe_load((CONFIG / f"v2611_dev/eval/eval_tier{tier}_dtest.yaml").read_text())
        specs = yaml.safe_load((CONFIG / f"data/val_data/inhouse/tier{tier}_dtest.yaml").read_text())
        assert len(specs) == union
        assert config["trainer"]["nnodes"] == 2 and config["trainer"]["n_gpus_per_node"] == 8
        assert not config["asr"]["context_aware"]["enable"]
        assert config["actor_rollout_ref"]["model"]["path"] == catalog["model"]
        assert "/40_merged/" in catalog["model"]
        for spec, entry in zip(specs, datasets, strict=True):
            source = spec["post_process"]["add_field"]["fields"]
            assert source["data_source"] == entry["data_source"] and source["language"] == entry["language"]
            assert source["prompt"].endswith(f"\nThe language is {entry['language']}.")
            assert "The languages are" not in source["prompt"]
            kwargs = config["_inhouse_rewards"][config["_inhouse_reward_map"][entry["data_source"]]]["reward_kwargs"]
            locale = entry.get("scoring_locale", entry["data_locale"]).lower()
            assert kwargs["locale"] == ({"ha-ne": "ha-ng"}.get(locale, locale))
            assert kwargs["compute_eer"] == ("eer" in entry["metrics"])
            if kwargs["compute_eer"]:
                assert (
                    kwargs["strict_eer"]
                    and kwargs["eer_mode"] == "nondisfluency"
                    and kwargs["eer_reference"] == "display"
                )


def test_comparison_uses_complete_equal_means_and_preserves_supplied_reference_average():
    spec = importlib.util.spec_from_file_location("tier_compare", CATALOG.with_name("compare.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    datasets = [
        dict(
            tier="Tier1",
            locale="en-US",
            metrics=["ter"],
            reference_labels={"ter": name},
            data_source=name,
            manifest=f"blob/{name}",
            reference_percent={"ter": percent},
        )
        for name, percent in (("a", 10), ("b", 50))
    ]
    reference = dict(Tier="Tier1", Locale="en-US", metric="ter", Dataset="average", percent=31)
    catalog = dict(datasets=datasets, references=[reference])
    summary = dict(
        cpu_replay_verified=True,
        datasets=[
            dict(data_source="a", dter=0.1, dter_n_err=1, dter_n_ref=10),
            dict(data_source="b", dter=0.5, dter_n_err=500, dter_n_ref=1000),
        ],
    )
    row = module.comparison_rows(catalog, {"tier1": summary})[0]
    assert row["ours_percent"] == 30
    assert row["reference_percent"] == 31 and row["reference_rounded_dataset_mean"] == 30
    assert row["difference_pp"] == -1
    summary["datasets"].pop()
    assert module.comparison_rows(catalog, {"tier1": summary})[0]["ours_percent"] is None
    summary["cpu_replay_verified"] = False
    assert module.comparison_rows(catalog, {"tier1": summary})[0]["completed_datasets"] == 0


def test_scoped_inventory_binding_does_not_wait_for_other_tiers(tmp_path, monkeypatch):
    import sys

    spec = importlib.util.spec_from_file_location("tier_generate", CATALOG.with_name("generate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    datasets = [dict(data_source=name, tier=tier, metrics=["ter"]) for name, tier in (("a", "Tier1"), ("b", "Tier2"))]
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(dict(datasets=datasets)))
    inventory = tmp_path / "inventory.json"
    receipt = dict(
        data_source="a",
        status="PUBLISHED_VERIFIED",
        published_sha256="hash",
        sha256="hash",
        source_locale="ar-BH",
        parents=2,
        segments=3,
        reference_manifest=dict(sha256="refs"),
        source_manifest=dict(sha256="segments"),
    )
    inventory.write_text(json.dumps(dict(datasets=[receipt, dict(data_source="b", status="FAILED")])))
    writes = []
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module, "write_configs", lambda catalog, tier: writes.append(tier))
    monkeypatch.setattr(sys, "argv", ["generate.py", "--inventory", str(inventory), "--tier", "Tier1"])
    module.main()
    result = json.loads(catalog_path.read_text())
    assert result["datasets"][0]["scoring_locale"] == "ar-BH"
    assert result["datasets"][0]["parents"] == 2
    assert result["datasets"][1] == datasets[1]
    assert writes == ["Tier1"]

    import pytest

    # Scoping must not weaken validation of any dataset in the selected Tier.
    receipt["published_sha256"] = "mismatched-readback"
    inventory.write_text(json.dumps(dict(datasets=[receipt, dict(data_source="b", status="FAILED")])))
    with pytest.raises(ValueError, match="Manifest not ready: a"):
        module.main()
    assert writes == ["Tier1"]


def test_source_audit_uses_exact_references_and_pinned_hash_not_estimated_size(tmp_path, monkeypatch):
    import hashlib
    import io

    spec = importlib.util.spec_from_file_location("tier_audit", CATALOG.with_name("audit_sources.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    uid = "8e42c3e0-bf88-4560-b385-70e56bb073c9"
    parent = dict(
        UUID="recording",
        Transcription="Bank",
        DisplayTranscription="<NE>Bank</NE>",
        locale="de-de",
        WavPath="corp/a.wav",
    )
    raw = (json.dumps(parent) + "\n").encode()
    entry = dict(
        data_source="banking",
        data_locale="de-DE",
        domain="Banking",
        reference_manifest="orange",
        estimated_corp_reference_bytes=1,
        txflow_id=uid,
        corp_reference_snapshot_uri="corp",
        corp_identity_snapshot_uri="identity",
        corp_snapshot_sha256=hashlib.sha256(raw).hexdigest(),
    )
    blobs = dict(corp=raw, identity=uid.encode(), orange=json.dumps({**parent, "WavPath": "orange/a.wav"}).encode())
    monkeypatch.setattr(module.bf, "BlobFile", lambda uri, mode: io.BytesIO(blobs[uri]))
    proof = module.audit_one(entry, tmp_path)
    assert proof["status"] == "VERIFIED"
    assert proof["corp_reference_bytes"] != proof["moe_estimated_reference_bytes"]
    blobs["orange"] = json.dumps({**parent, "DisplayTranscription": "Bank"}).encode()
    proof = module.audit_one(entry, tmp_path)
    assert proof["status"] == "FAILED" and "Changed DisplayTranscription" in proof["traceback"]
    blobs["orange"] = raw
    blobs["corp"] = raw + b"\n"
    proof = module.audit_one(entry, tmp_path)
    assert proof["status"] == "FAILED" and "Pinned Corp snapshot changed" in proof["traceback"]


def test_preparation_does_not_reuse_stale_reference_uri(tmp_path):
    import pytest

    spec = importlib.util.spec_from_file_location("tier_prepare", CATALOG.with_name("prepare.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    directory = tmp_path / "Tier1" / "banking"
    directory.mkdir(parents=True)
    (directory / "receipt.json").write_text(
        json.dumps(dict(status="PUBLISHED_VERIFIED", reference_manifest=dict(uri="old")))
    )
    with pytest.raises(AssertionError, match="Changed cached reference_manifest URI"):
        module.prepare_one(dict(tier="Tier1", data_source="banking", reference_manifest="new"), tmp_path, True, True)


def test_preparation_retains_and_records_original_empty_references(tmp_path):
    spec = importlib.util.spec_from_file_location("tier_prepare", CATALOG.with_name("prepare.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = dict(
        tier="Tier3",
        data_source="gu_in__dictation",
        manifest="unused-publication",
        domain="Dictation",
        reference_root="az://account/data/gu-IN",
        language="Gujarati",
        locale="gu-IN",
        data_locale="gu-IN",
        metrics=["ter"],
        reference_manifest="original-reference",
        source_manifest="original-segments",
    )
    parent = dict(UUID="blank", Transcription="", DisplayTranscription="", locale="gu-IN", WavPath="corp/blank.wav")
    audio = entry["reference_root"] + "/Dictation/wav/blank.wav"
    clip = dict(
        parent, WavPath=audio + "#0:3.29", parent_audio_path=audio, seg_index=0, n_segments=1, seg_start=0, seg_end=3.29
    )
    directory = tmp_path / entry["tier"] / entry["data_source"]
    directory.mkdir(parents=True)
    inputs = {"reference_manifest.jsonl": parent, "source_manifest.jsonl": clip}
    for name, row in inputs.items():
        (directory / name).write_text(json.dumps(row) + "\n")
    receipt = module.prepare_one(entry, tmp_path, publish=False)
    assert receipt["status"] == "VALIDATED_LOCAL"
    assert receipt["parents"] == receipt["segments"] == 1
    assert receipt["empty_reference_parent_ids"] == {"text": ["blank"], "entity_transcription": ["blank"]}
    row = json.loads((directory / "parents.jsonl").read_text())
    assert row["text"] == row["entity_transcription"] == ""
    assert row["audio_path"] == [clip["WavPath"]]
    for name, original in inputs.items():
        assert json.loads((directory / name).read_text()) == original


def test_future_tier_generation_keeps_locale_prompt_and_scorer_routes(tmp_path, monkeypatch):
    from recipe.phimm.data.prompts import get_task_output, get_task_prompt

    spec = importlib.util.spec_from_file_location("tier_locale_generate", CATALOG.with_name("generate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for subdir in ["data/val_data/inhouse", "v2611_dev/eval"]:
        (tmp_path / subdir).mkdir(parents=True)
    monkeypatch.setattr(module, "CONFIG", tmp_path)
    entries = [
        dict(data_source="taiwan", language="Chinese", data_locale="zh-TW", metrics=["ter", "eer"]),
        dict(data_source="serbian", language="Serbian", data_locale="sr-RS", metrics=["ter"]),
        dict(data_source="hausa", language="Hausa", data_locale="ha-NE", metrics=["ter"]),
        dict(data_source="tok", language="Tok Pisin", data_locale="tpi-PG", metrics=["ter"]),
        dict(data_source="norwegian", language="Norwegian Bokmål", data_locale="nb-NO", metrics=["ter"]),
    ]
    catalog = dict(
        datasets=[
            dict(d, tier="Tier2", locale=d["data_locale"], manifest="immutable/" + d["data_source"]) for d in entries
        ]
    )
    module.write_configs(catalog, "Tier2")
    specs = yaml.safe_load((tmp_path / "data/val_data/inhouse/tier2_dtest.yaml").read_text())
    config = yaml.safe_load((tmp_path / "v2611_dev/eval/eval_tier2_dtest.yaml").read_text())
    for entry, generated in zip(entries, specs, strict=True):
        task = generated["add_task_info"]
        assert task["locale"] == task["output_locale"] == entry["data_locale"]
        assert "prompt" not in generated["post_process"]["add_field"]["fields"]
        prompt = get_task_prompt(style=task["style"], language=task["language"], locale=task["locale"])
        assert f"The language is {entry['language']}." in prompt
        reward = config["_inhouse_rewards"][config["_inhouse_reward_map"][entry["data_source"]]]["reward_kwargs"]
        assert reward["locale"] == {"ha-NE": "ha-ng"}.get(entry["data_locale"], entry["data_locale"].lower())
        if entry["data_source"] == "taiwan":
            assert prompt.endswith(" Use Traditional Chinese for the transcription.")
            assert get_task_output("display", task["language"], "臺灣", locale=task["output_locale"]) == (
                "<src=Chinese><tgt=Taiwanese>\n<READABLE>\n臺灣"
            )
            assert reward["strict_eer"] and reward["eer_reference"] == "display"
    assert not (tmp_path / "data/val_data/inhouse/tier1_dtest.yaml").exists()
