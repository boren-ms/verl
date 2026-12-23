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
"""Read-only production preflight for the seven en-US datasets with verb prompt, fixed TER and annotated-five EER."""

import argparse
import hashlib
import json
import os
import pathlib
import struct
import subprocess

import blobfile as bf
import ray
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from ray.job_submission import JobSubmissionClient
from ray.util.placement_group import placement_group_table

from recipe.phimm.agentic.dataset import ASRDataset
from recipe.phimm.agentic.details import expand_segments
from recipe.phimm.utils.audio import load_audio


def main():
    """Audit the requested production configuration and idle capacity before submission."""
    p = argparse.ArgumentParser()
    p.add_argument("case")
    a = p.parse_args()
    request = json.loads(pathlib.Path(__file__).with_name("request.json").read_text())
    c = request["cases"][a.case]
    OmegaConf.register_new_resolver("eval", lambda x: eval(x, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(
        config_dir=str(pathlib.Path("/root/code/verl/plugins/phimm/src/recipe/phimm/config/v2611_dev/eval")),
        version_base=None,
    ):
        cfg = compose(config_name=request["config_name"], overrides=c["overrides"])
    OmegaConf.resolve(cfg)
    assert cfg.trainer.val_only and cfg.trainer.resume_mode == "disable"
    assert cfg.trainer.nnodes == 1 and cfg.trainer.n_gpus_per_node == 8
    assert cfg.actor_rollout_ref.model.lora_rank == 0
    assert cfg.actor_rollout_ref.model.path == c["model_uri"]
    assert cfg.asr.context_aware.enable == c["context_enable"]
    assert cfg.asr.context_aware.chain_size == c["chain_size"]
    assert (
        cfg.asr.context_aware.max_history == c["max_history"] and cfg.asr.context_aware.validation_source == "generated"
    )
    assert cfg.asr.context_aware.mode == "text" and cfg.data.max_audio_dur == 60
    from recipe.phimm.data.prompts import get_task_prompt

    expected_prompt = [{"role": "user", "content": get_task_prompt(style="verb", language="English", lang_hint=True)}]
    manifest_evidence = []
    expected = {}
    for entry in c["manifest_evidence"]:
        path = entry["uri"]
        manifest = bf.BlobFile(path, "rb").read()
        rows = [json.loads(line) for line in manifest.splitlines() if line.strip()]
        for row in rows:
            key = (row["data_source"], str(row["id"]))
            assert key not in expected
            expected[key] = row
        manifest_evidence.append(
            {
                "uri": path,
                "sha256": hashlib.sha256(manifest).hexdigest(),
                "parents": len(rows),
                "segments": sum(len(row["audio_path"]) for row in rows),
            }
        )
    ds = ASRDataset(cfg.data.val_files, None, cfg.data)
    assert len(ds) == 270, (len(ds), len(ds.ds))
    parents = []
    seen = set()
    audio_sources = set()
    for i in range(len(ds)):
        row = ds[i]
        segments = expand_segments(row)
        info = row["extra_info"]
        key = (row["data_source"], str(info["id"]))
        assert key in expected and key not in seen
        source = expected[key]
        seen.add(key)
        ref = row["reward_model"]["ground_truth"]
        assert ref == source["text"] and info["entity_transcription"] == source["entity_transcription"]
        assert row["prompt"] == expected_prompt
        paths = [seg["audio_path"] for seg in segments]
        assert paths == source["audio_path"] and len(paths) == int(info["n_segments"])
        if row["data_source"] not in audio_sources:
            audio, sample_rate = load_audio(segments[0], None)
            assert len(audio) > 0 and sample_rate == 16000
            audio_sources.add(row["data_source"])
        parents.append(
            {
                "id": str(info["id"]),
                "source": row["data_source"],
                "segments": len(segments),
                "reference_sha256": hashlib.sha256(ref.encode()).hexdigest(),
                "paths_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
            }
        )
    assert seen == set(expected)
    assert audio_sources == set(request["data_sources"])
    assert sum(x["segments"] for x in parents) == 5394
    scorers = OmegaConf.to_container(cfg.rewards, resolve=True)
    assert scorers["val_inhouse_ter"]["reward_kwargs"] == {"locale": "en-us", "compute_eer": False}
    assert scorers["val_inhouse_entity"]["reward_kwargs"] == {
        "locale": "en-us",
        "compute_eer": True,
        "strict_eer": True,
        "eer_reference": "display",
        "eer_mode": "nondisfluency",
    }
    for group in cfg.data.val_data:
        for entry in group:
            assert dict(entry.add_task_info) == {"style": "verb", "language": "English", "lang_hint": True}
            src = entry.post_process.add_field.fields.data_source
            assert cfg.reward_map[src] == (
                "val_inhouse_ter" if src in ("conversation", "dictation") else "val_inhouse_entity"
            )
    assert cfg.actor_rollout_ref.rollout.val_kwargs.temperature == 0
    import threading

    import recipe.phimm.reward.asr_inhouse_measure as measure

    assert isinstance(measure._TER_BACKENDS, threading.local), "Fixed thread-local TER backend required"
    assert measure.TER_VERSION == "2.22.1"
    from recipe.phimm.reward.asr_inhouse_measure import ensure_pack_dir

    pack = ensure_pack_dir(None)
    from recipe.phimm.reward.asr_inhouse_measure import eval_score

    smoke = eval_score("Hello world.", "Hello world.", locale="en-us", compute_eer=False)
    assert smoke["dter_n_err"] == 0 and smoke["dter_n_ref"] > 0 and "eer" not in smoke
    entity_smoke = eval_score(
        "John Smith.",
        "<NE>John Smith</NE>.",
        locale="en-us",
        compute_eer=True,
        strict_eer=True,
        eer_reference="display",
        eer_mode="nondisfluency",
    )
    assert entity_smoke["eer_n_ref"] > 0 and entity_smoke["eer_n_err"] == 0
    uri = c["model_uri"].rstrip("/")
    assets = list(bf.listdir(uri))
    assert "config.json" in assets and "tokenizer_config.json" in assets
    config = json.loads(bf.BlobFile(uri + "/config.json").read())
    weights = []
    if "model.safetensors.index.json" in assets:
        index = json.loads(bf.BlobFile(uri + "/model.safetensors.index.json").read())
        weights = sorted(set(index["weight_map"].values()))
    elif "model.safetensors" in assets:
        weights = ["model.safetensors"]
    else:
        raise AssertionError(("Missing full safetensors", assets))
    for name in weights:
        assert bf.stat(uri + "/" + name).size > 0
    if a.case != "baseline":
        proof = json.loads(bf.BlobFile(uri + "/export_proof.json").read())
        assert proof["checkpoint_step"] == 2082 and proof["lora_rank"] == 320 and proof["lora_alpha"] == 640
        assert proof["no_adapters"] and proof["no_key_collisions"]
        with bf.BlobFile(uri + "/model.safetensors", "rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        names = [x for x in header if x != "__metadata__"]
        assert len(names) == 781 and not any("lora_" in x or ".base_layer." in x for x in names)
    # Exercise the exact production HF asset loaders before allocating an evaluator.
    from transformers import AutoConfig

    from verl.utils import hf_processor, hf_tokenizer

    asset_root = pathlib.Path("/tmp/inhouse_enus_verb_history_preflight") / a.case / "hf"
    asset_root.mkdir(parents=True, exist_ok=True)
    for name in assets:
        # Export completion is a receipt added after the model asset inventory.
        if (
            name.endswith((".json", ".py", ".txt", ".jinja", ".model", ".tiktoken"))
            and not name.endswith(".index.json")
            and name != "export_completion.json"
        ):
            data = bf.BlobFile(uri + "/" + name, "rb").read()
            (asset_root / name).write_bytes(data)
            if a.case != "baseline":
                recorded = next(x for x in request["export_assets"] if x["path"].rsplit("/", 1)[-1] == name)
                assert hashlib.sha256(data).hexdigest() == recorded["sha256"]
    model_config = AutoConfig.from_pretrained(str(asset_root), trust_remote_code=True)
    tokenizer = hf_tokenizer(str(asset_root), trust_remote_code=True)
    processor = hf_processor(str(asset_root), trust_remote_code=True)
    assert processor is not None and len(tokenizer) > 0
    assert cfg.asr.context_aware.max_terms == -1
    assert cfg.data.max_prompt_length == cfg.actor_rollout_ref.rollout.prompt_length == 65536
    assert cfg.data.max_model_length == cfg.actor_rollout_ref.rollout.max_model_len == 66304
    # Bound startup profiling/activation memory independently of context length.
    # The base interpolation (32 * 66304) OOMs before any decode on H100 80GB.
    assert cfg.actor_rollout_ref.rollout.max_num_batched_tokens == 8192
    assert cfg.actor_rollout_ref.rollout.enable_chunked_prefill
    from vllm.config import SchedulerConfig

    scheduler_probe = SchedulerConfig(
        max_model_len=66304,
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        enable_chunked_prefill=True,
        is_multimodal_model=True,
        is_encoder_decoder=False,
    )
    assert scheduler_probe.max_num_batched_tokens == 8192
    assert cfg.actor_rollout_ref.rollout.custom.validation_response_length == 512
    assert int(model_config.max_position_embeddings) >= 66304
    # Audit exact processor audio expansion and the completed H2 hypotheses,
    # replayed as longer windows. New generation still fails closed at the limit.
    import numpy as np

    from recipe.phimm.agentic.context_prompt import ContextPrompt

    safety_audio = np.zeros(60 * 16000, dtype=np.float32)
    chat = processor if getattr(processor, "chat_template", None) else tokenizer
    base_text = chat.apply_chat_template(
        expected_prompt,
        add_generation_prompt=True,
        tokenize=False,
        **dict(cfg.data.get("apply_chat_template_kwargs", {})),
    )
    expanded = processor(text=[base_text], audios=[(safety_audio, 16000)], return_tensors="pt")
    audio_prompt_tokens = len(expanded["input_ids"][0])
    historical_peak = 0
    max_segment_reencoded = 0
    source_hashes = {}
    prior = request["history2_result_root"].rstrip("/")
    for name in request["data_sources"]:
        data = bf.BlobFile(prior + "/" + name + "/0.jsonl", "rb").read()
        source_hashes[name] = hashlib.sha256(data).hexdigest()
        assert source_hashes[name] == request["history2_source_hashes"][name]
        for line in data.splitlines():
            if not line.strip():
                continue
            detail = json.loads(json.loads(line)["asr_detail"])
            history = ContextPrompt("text", max_history=c["max_history"], max_terms=-1)
            for response in detail["segment_outputs"]:
                messages = [
                    {
                        "role": "user",
                        "content": expected_prompt[0]["content"] + ("\n" + history.prompt if history.prompt else ""),
                    }
                ]
                text = chat.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **dict(cfg.data.get("apply_chat_template_kwargs", {})),
                )
                size = len(tokenizer.encode(text, add_special_tokens=False)) + audio_prompt_tokens
                historical_peak = max(historical_peak, size)
                max_segment_reencoded = max(
                    max_segment_reencoded, len(tokenizer.encode(response, add_special_tokens=False))
                )
                history.observe(response)
    budget = 512 * c["max_history"] + audio_prompt_tokens + 1024
    assert max_segment_reencoded <= 1024
    assert max(budget, historical_peak) < cfg.actor_rollout_ref.rollout.prompt_length
    prompt_safety_audit = dict(
        audio60_prompt_tokens=audio_prompt_tokens,
        historical_h2_replay_peak=historical_peak,
        max_segment_reencoded=max_segment_reencoded,
        generated_token_budget=budget,
        max_history=c["max_history"],
        prompt_limit=65536,
        model_limit=66304,
        source_hashes=source_hashes,
        no_silent_truncation=True,
    )
    ray.init(address="auto", log_to_driver=False)
    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0]
    assert len(nodes) == 1 and nodes[0]["Resources"]["GPU"] == 8
    placements = placement_group_table()
    assert not any(v["state"] not in ("REMOVED", "DEAD") for v in placements.values()), placements
    client = JobSubmissionClient("http://127.0.0.1:9209")
    native_jobs = client.list_jobs()
    active = [
        j
        for j in native_jobs
        if str(j.status) in ("RUNNING", "PENDING")
        and not (
            getattr(j.type, "value", j.type) == "DRIVER"
            and j.driver_info
            and str(j.driver_info.pid) == str(os.getpid())
        )
    ]
    active = [j for j in active if str(j.job_id) != ray.get_runtime_context().get_job_id().hex()]
    assert not active, active
    jobs = [{"submission_id": j.submission_id, "status": str(j.status), "type": str(j.type)} for j in native_jobs]
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True
    )
    assert not apps.strip(), apps
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"], text=True
    )
    assert len(gpus.strip().splitlines()) == 8
    result = {
        "scheduler_memory_audit": {
            "max_num_batched_tokens": 8192,
            "max_model_len": 66304,
            "enable_chunked_prefill": True,
        },
        "prompt_safety_audit": prompt_safety_audit,
        "case": a.case,
        "parents": parents,
        "segment_rows": 5394,
        "parent_groups": 270,
        "manifest_evidence": manifest_evidence,
        "scorer_package_dir": str(pack),
        "model_uri": uri,
        "model_weights": weights,
        "model_config": config,
        "model_config_class": type(model_config).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "processor_class": type(processor).__name__,
        "config_yaml": OmegaConf.to_yaml(cfg),
        "nodes": nodes,
        "jobs": jobs,
        "placements": placements,
        "gpu_apps": apps,
        "gpus": gpus,
        "processes": subprocess.check_output(["ps", "-eo", "pid,ppid,etime,args"], text=True),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    print("PREFLIGHT_JSON=" + json.dumps(result, default=str))
    ray.shutdown()


if __name__ == "__main__":
    main()
