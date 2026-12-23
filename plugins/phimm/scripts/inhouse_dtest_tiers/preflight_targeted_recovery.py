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
"""Read-only production checks for one exact multilingual Tier on two GPU nodes."""

import argparse
import hashlib
import json
import pathlib
import subprocess
import threading

import blobfile as bf
import ray
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from ray.job_submission import JobSubmissionClient
from ray.util.placement_group import placement_group_table

from recipe.phimm.agentic.dataset import ASRDataset
from recipe.phimm.agentic.details import expand_segments
from recipe.phimm.reward import asr_inhouse_measure as measure
from recipe.phimm.utils.audio import load_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    args = parser.parse_args()
    request = json.loads(pathlib.Path(__file__).with_name("targeted_recovery_request.json").read_text())
    case = request["cases"][args.case]
    OmegaConf.register_new_resolver("eval", lambda x: eval(x, {"__builtins__": {}}, {}), replace=True)
    directory = pathlib.Path(__file__).resolve().parents[2] / "src/recipe/phimm/config/v2611_dev/eval"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name=case["config_name"], overrides=case["overrides"])
    OmegaConf.resolve(cfg)
    assert cfg.trainer.val_only and cfg.trainer.resume_mode == "disable"
    assert cfg.trainer.nnodes == 2 and cfg.trainer.n_gpus_per_node == 8
    assert cfg.actor_rollout_ref.model.path == case["model_uri"] and cfg.actor_rollout_ref.model.lora_rank == 0
    assert not cfg.asr.context_aware.enable and cfg.data.max_audio_dur == 60
    assert cfg.actor_rollout_ref.rollout.val_kwargs.temperature == 0
    assert isinstance(measure._TER_BACKENDS, threading.local) and measure.TER_VERSION == "2.22.1"
    assert measure.SPEECHINSIGHT_VERSION == "2.28.4"
    catalog = json.loads(pathlib.Path(__file__).with_name("targeted_recovery_catalog.json").read_text())
    selected = [d for d in catalog["datasets"] if d["data_source"] in case["datasets"]]
    assert len(selected) == case["dataset_count"]
    expected, evidence = {}, []
    configs = {e.post_process.add_field.fields.data_source: e for group in cfg.data.val_data for e in group}
    for entry in selected:
        raw = bf.BlobFile(entry["manifest"], "rb").read()
        assert hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert len(rows) == entry["parents"]
        assert sum(len(row["audio_path"]) for row in rows) == entry["segments"]
        source = entry["data_source"]
        expected.update({(source, str(r["id"])): r for r in rows})
        config = configs[source]
        assert config.jsonl_paths == entry["manifest"]
        assert config.add_task_info.style == "display" and config.add_task_info.lang_hint
        assert config.add_task_info.language == entry["language"]
        locale = entry["scoring_locale"].lower()
        if locale == "ha-ne":
            locale = "ha-ng"
        kwargs = OmegaConf.to_container(cfg.rewards[cfg.reward_map[source]].reward_kwargs)
        assert kwargs["locale"] == locale and kwargs["compute_eer"] == ("eer" in entry["metrics"])
        if kwargs["compute_eer"]:
            assert (
                kwargs["strict_eer"] and kwargs["eer_mode"] == "nondisfluency" and kwargs["eer_reference"] == "display"
            )
        evidence.append({**entry, "reward_kwargs": kwargs})
    dataset = ASRDataset(cfg.data.val_files, None, cfg.data)
    assert len(dataset) == len(expected)
    seen, audios = set(), set()
    count = 0
    for i in range(len(dataset)):
        row = dataset[i]
        info, source = row["extra_info"], row["data_source"]
        key = (source, str(info["id"]))
        assert key in expected and key not in seen
        seen.add(key)
        original = expected[key]
        assert row["reward_model"]["ground_truth"] == original["text"]
        assert info["entity_transcription"] == original["entity_transcription"]
        language = original["language"]
        prompt = "Transcribe the audio clip into text.<audio>\nThe language is " + language + "."
        assert row["prompt"] == [{"role": "user", "content": prompt}]
        segments = expand_segments(row)
        assert [x["audio_path"] for x in segments] == original["audio_path"]
        assert len(segments) == info["n_segments"]
        count += len(segments)
        if True:  # Every one of the eleven recovery segments must load.
            for segment in segments:
                audio, rate = load_audio(segment, None)
                assert len(audio) > 0 and rate == 16000 and len(audio) / rate <= 60.01
            audios.add(source)
    assert seen == set(expected) and count == sum(d["segments"] for d in selected)
    assert audios == set(case["datasets"])
    # Check every locale in its own process: TER keeps mutable per-locale
    # normalizers and this avoids retaining 100+ backends in one preflight.
    measure.ensure_pack_dir(None)
    locale_results = []
    for locale, entity in sorted({(x["reward_kwargs"]["locale"], x["reward_kwargs"]["compute_eer"]) for x in evidence}):
        kwargs = dict(locale=locale, compute_eer=entity)
        if entity:
            kwargs.update(strict_eer=True, eer_reference="display", eer_mode="nondisfluency")
        code = (
            "import json;from recipe.phimm.reward.asr_inhouse_measure import eval_score;"
            f"v=eval_score('John Smith', '<NE>John Smith</NE>', **{kwargs!r});"
            "assert v['dter_n_ref']>0 and v['dter_n_err']==0,v;"
            + ("assert v['eer_n_ref']>0 and v['eer_n_err']==0,v;" if entity else "")
            + "print(json.dumps(v))"
        )
        run = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=180)
        assert run.returncode == 0, (locale, entity, run.stdout, run.stderr)
        locale_results.append(dict(locale=locale, compute_eer=entity, stdout=run.stdout))
    uri = case["model_uri"].rstrip("/")
    assets = list(bf.listdir(uri))
    assert "config.json" in assets and "tokenizer_config.json" in assets
    if "model.safetensors.index.json" in assets:
        index = json.loads(bf.BlobFile(uri + "/model.safetensors.index.json").read())
        weights = sorted(set(index["weight_map"].values()))
    else:
        assert "model.safetensors" in assets
        weights = ["model.safetensors"]
    assert all(bf.stat(uri + "/" + name).size > 0 for name in weights)
    asset_root = pathlib.Path("/tmp/inhouse_tiers_step40_preflight/hf")
    asset_root.mkdir(parents=True, exist_ok=True)
    for name in assets:
        if name.endswith((".json", ".py", ".txt", ".jinja", ".model", ".tiktoken")) and not name.endswith(
            ".index.json"
        ):
            (asset_root / name).write_bytes(bf.BlobFile(uri + "/" + name, "rb").read())
    from transformers import AutoConfig

    from verl.utils import hf_processor, hf_tokenizer

    model_config = AutoConfig.from_pretrained(str(asset_root), trust_remote_code=True)
    tokenizer = hf_tokenizer(str(asset_root), trust_remote_code=True)
    processor = hf_processor(str(asset_root), trust_remote_code=True)
    assert processor is not None and len(tokenizer) > 0
    ray.init(address="auto", log_to_driver=False)
    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0]
    assert len(nodes) == 2 and all(n["Resources"]["GPU"] == 8 for n in nodes)
    placements = placement_group_table()
    assert not any(v["state"] not in ("REMOVED", "DEAD") for v in placements.values())
    jobs = JobSubmissionClient("http://127.0.0.1:9209").list_jobs()
    own_id = ray.get_runtime_context().get_job_id()
    own_id = own_id if isinstance(own_id, str) else own_id.hex()
    active = [j for j in jobs if str(j.status) in ("RUNNING", "PENDING") and str(j.job_id) != own_id]
    assert not active, active
    result = dict(
        case=args.case,
        parents=len(expected),
        segments=count,
        manifest_evidence=evidence,
        model_uri=uri,
        model_weights=weights,
        model_config_class=type(model_config).__name__,
        tokenizer_class=type(tokenizer).__name__,
        processor_class=type(processor).__name__,
        config_yaml=OmegaConf.to_yaml(cfg),
        locale_smokes=locale_results,
        nodes=nodes,
        placements=placements,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    print("PREFLIGHT_JSON=" + json.dumps(result, default=str), flush=True)
    ray.shutdown()


if __name__ == "__main__":
    main()
