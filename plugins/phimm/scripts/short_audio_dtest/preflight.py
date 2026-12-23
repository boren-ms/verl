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
"""Audit the composed ShortAudio recipe, exact references and allocated node."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import blobfile as bf
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent


def audit_model(uri, export_receipt=None):
    uri = uri.rstrip("/")
    index_uri = uri + "/model.safetensors.index.json"
    if bf.exists(index_uri):
        with bf.BlobFile(index_uri, "rb") as stream:
            raw = stream.read()
        index = json.loads(raw)
        weights = sorted(set(index["weight_map"].values()))
        index_sha256 = hashlib.sha256(raw).hexdigest()
    else:
        weights, index_sha256 = ["model.safetensors"], None
    shards = {}
    shapes = {}
    for name in weights:
        size = bf.stat(uri + "/" + name).size
        with bf.BlobFile(uri + "/" + name, "rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            assert 0 < header_size < 100_000_000, (name, header_size)
            raw = stream.read(header_size)
        header = json.loads(raw)
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        assert not shapes.keys() & tensors.keys()
        shapes.update({k: v["shape"] for k, v in tensors.items()})
        assert tensors and max(v["data_offsets"][1] for v in tensors.values()) + 8 + header_size == size
        shards[name] = dict(bytes=size, tensors=len(tensors), header_sha256=hashlib.sha256(raw).hexdigest())
    if export_receipt is not None:
        receipt = json.loads(export_receipt.read_text())
        assert receipt["phase"] == "SUCCEEDED" and receipt["readback_sha256_verified"]
        assert receipt["output_uri"].rstrip("/") == uri
        proof = receipt["export_proof"]
        assert proof["checkpoint_step"] == 3291
        assert proof["checkpoint_uri"].rstrip("/") + "/hf_export" == uri
        assert proof["tensor_count"] == sum(shard["tensors"] for shard in shards.values())
        assert shapes == proof["tensor_shapes"]
        uploaded_paths = {item["path"] for item in receipt["uploaded"]}
        assert len(uploaded_paths) == len(receipt["uploaded"])
        assert {uri + "/" + name for name in weights} <= uploaded_paths
        from verl.utils.fs import copy_to_local

        local = Path(copy_to_local(uri))
        assets = {}
        for item in receipt["uploaded"]:
            path = item["path"]
            assert path.startswith(uri + "/")
            assert bf.stat(path).size == item["size_bytes"]
            cached = local / path.removeprefix(uri + "/")
            assert cached.stat().st_size == item["size_bytes"]
            with cached.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"], path
            if not path.endswith(".safetensors"):
                with bf.BlobFile(path, "rb") as stream:
                    digest = hashlib.sha256(stream.read()).hexdigest()
                assert digest == item["sha256"], path
                assets[path.rsplit("/", 1)[-1]] = digest
        return dict(
            model=uri,
            shards=shards,
            assets=assets,
            checkpoint_step=3291,
            local_cache=str(local),
            all_export_file_sha256_verified=True,
            export_receipt_sha256=hashlib.sha256(export_receipt.read_bytes()).hexdigest(),
        )
    assets = {}
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json", "export_provenance.json"):
        with bf.BlobFile(uri + "/" + name, "rb") as stream:
            raw = stream.read()
        assets[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), content=json.loads(raw))
    provenance = assets["export_provenance.json"]["content"]
    assert provenance["tag"] == "2611s3a" and provenance["step"] == 40
    assert provenance["target"].rstrip("/") == uri
    assert provenance["tensor_count"] == sum(shard["tensors"] for shard in shards.values())
    for name in ("tokenizer_config.json", "preprocessor_config.json"):
        assert assets[name]["sha256"] == provenance["assets_sha256"][name]
    return dict(model=uri, index_sha256=index_sha256, shards=shards, assets=assets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", action="store_true", help="Also audit Ray, model assets and source audio")
    parser.add_argument("--config-name", default="eval_short_audio")
    parser.add_argument("--catalog", type=Path, default=HERE / "catalog_compact.json")
    parser.add_argument("--override", action="append", default=[], help="Exact Hydra override; repeatable")
    parser.add_argument("--export-receipt", type=Path, help="Verified V4 step3291 export receipt")
    args = parser.parse_args()
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.data.prompts import get_task_prompt

    OmegaConf.register_new_resolver("eval", lambda x: eval(x, {"__builtins__": {}}, {}), replace=True)
    directory = HERE.parents[1] / "src/recipe/phimm/config/v2611_dev/eval"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.override)
    OmegaConf.resolve(cfg)
    catalog = json.loads(args.catalog.read_text())
    assert cfg.trainer.nnodes == 1 and cfg.trainer.n_gpus_per_node == 8
    assert cfg.trainer.val_only and cfg.trainer.resume_mode == "disable"
    assert cfg.actor_rollout_ref.model.path == catalog["model"] and cfg.actor_rollout_ref.model.lora_rank == 0
    assert cfg.actor_rollout_ref.rollout.val_kwargs.temperature == 0
    assert not cfg.asr.context_aware.enable and cfg.data.max_audio_dur == 30
    expected, specs = {}, {}
    for spec in cfg.data.val_data[0]:
        source = spec.post_process.add_field.fields.data_source
        specs[source] = spec
    assert set(specs) == {d["data_source"] for d in catalog["datasets"]}
    for entry in catalog["datasets"]:
        assert specs[entry["data_source"]].jsonl_paths == entry["manifest"]
        with bf.BlobFile(entry["manifest"], "rb") as stream:
            raw = stream.read()
        assert hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert len(rows) == entry["recordings"]
        source = entry["data_source"]
        for row in rows:
            key = source, row["id"]
            assert key not in expected
            expected[key] = row
        assert cfg.rewards[cfg.reward_map[source]].reward_kwargs.locale == entry["Locale"].lower()
    ds = ASRDataset(cfg.data.val_files, None, cfg.data)
    assert len(ds) == len(expected) == catalog["recordings"]
    seen, audio_samples = set(), {}
    for i in range(len(ds)):
        row = ds[i]
        source, info = row["data_source"], row["extra_info"]
        key = source, str(info["id"])
        assert key in expected and key not in seen
        seen.add(key)
        original = expected[key]
        assert row["reward_model"]["ground_truth"] == original["text"]
        assert info["entity_transcription"] == original["entity_transcription"]
        task = OmegaConf.to_container(specs[source].add_task_info)
        task.pop("output_locale", None)
        prompt = get_task_prompt(**task)
        assert row["prompt"] == [{"role": "user", "content": prompt}]
        segments = expand_segments(row)
        assert [s["audio_path"] for s in segments] == original["audio_path"]
        audio_samples.setdefault(source, segments[0])
    assert seen == set(expected)
    result = dict(recordings=len(ds), datasets=len(specs), model=catalog["model"], all_references_verified=True)
    if args.runtime:
        import ray
        from ray.job_submission import JobSubmissionClient
        from ray.util.placement_group import placement_group_table

        from recipe.phimm.reward import asr_inhouse_measure as measure
        from recipe.phimm.utils.audio import load_audio

        measure.ensure_pack_dir(None)
        tests = []
        for locale in sorted({d["Locale"].lower() for d in catalog["datasets"]}):
            code = (
                "from recipe.phimm.reward.asr_inhouse_measure import eval_score;"
                f"x=eval_score('1', '1', locale={locale!r});"
                "assert x['dter_n_err']==0 and x['dter_n_ref']>0,x;print(x)"
            )
            p = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=180)
            assert p.returncode == 0, (locale, p.stdout, p.stderr)
            tests.append(dict(locale=locale, stdout=p.stdout))
        for source, segment in audio_samples.items():
            audio, rate = load_audio(segment, None)
            assert rate == 16000 and 0 < len(audio) / rate <= 30
        model_audit = audit_model(catalog["model"], args.export_receipt)
        ray.init(address="auto", log_to_driver=False)
        nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0]
        assert len(nodes) == 1 and nodes[0]["Resources"]["GPU"] == 8
        assert not any(v["state"] not in ("REMOVED", "DEAD") for v in placement_group_table().values())
        address = ray._private.worker.global_worker.node.address_info["webui_url"]
        jobs = JobSubmissionClient("http://" + address).list_jobs()
        own = ray.get_runtime_context().get_job_id()
        own = own if isinstance(own, str) else own.hex()
        active = [j for j in jobs if str(j.status) in ("RUNNING", "PENDING") and str(j.job_id) != own]
        assert not active, active
        result.update(runtime_verified=True, locales=tests, model_audit=model_audit, gpu_nodes=len(nodes))
        ray.shutdown()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    OmegaConf.save(cfg, args.output.with_suffix(".resolved.yaml"))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
