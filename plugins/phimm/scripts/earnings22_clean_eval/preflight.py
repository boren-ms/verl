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
"""Read-only production preflight for the complete clean Earnings22 evaluation."""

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
assert cfg.asr.context_aware.max_history == 2 and cfg.asr.context_aware.validation_source == "generated"
assert cfg.asr.context_aware.mode == "text" and cfg.data.max_audio_dur is None
manifest = bf.BlobFile(request["dataset_uri"], "rb").read()
assert hashlib.sha256(manifest).hexdigest() == request["manifest_sha256"]
ds = ASRDataset(cfg.data.val_files, None, cfg.data)
assert len(ds) == 6 and len(ds.ds) == 273, (len(ds), len(ds.ds))
parents = []
for i in range(len(ds)):
    row = ds[i]
    segments = expand_segments(row)
    assert row["data_source"] == "earnings22_cleaned_aa"
    info = row["extra_info"]
    ref = row["reward_model"]["ground_truth"]
    assert ref and isinstance(ref, str)
    assert len(segments) == int(segments[0]["extra_info"]["n_segments"])
    assert [int(x["extra_info"]["seg_index"]) for x in segments] == list(range(len(segments)))
    audio, sample_rate = load_audio(segments[0], None)
    assert len(audio) > 0 and sample_rate == 16000
    parents.append(
        {
            "id": str(info["id"]),
            "segments": len(segments),
            "reference_sha256": hashlib.sha256(ref.encode()).hexdigest(),
            "audio_samples_first_segment": len(audio),
        }
    )
assert sum(x["segments"] for x in parents) == 273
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
from transformers import AutoConfig  # noqa: E402 - import after runtime setup/checks

from verl.utils import hf_processor, hf_tokenizer  # noqa: E402 - import after runtime setup/checks

asset_root = pathlib.Path("/tmp/e22clean_preflight") / a.case / "hf"
asset_root.mkdir(parents=True, exist_ok=True)
for name in assets:
    # This upload receipt is provenance metadata, not a model loader asset.
    if name == "export_completion.json":
        continue
    if name.endswith((".json", ".py", ".txt", ".jinja", ".model", ".tiktoken")) and not name.endswith(".index.json"):
        data = bf.BlobFile(uri + "/" + name, "rb").read()
        (asset_root / name).write_bytes(data)
        if a.case != "baseline":
            recorded = next(x for x in request["export_assets"] if x["path"].rsplit("/", 1)[-1] == name)
            assert hashlib.sha256(data).hexdigest() == recorded["sha256"]
model_config = AutoConfig.from_pretrained(str(asset_root), trust_remote_code=True)
tokenizer = hf_tokenizer(str(asset_root), trust_remote_code=True)
processor = hf_processor(str(asset_root), trust_remote_code=True)
assert processor is not None and len(tokenizer) > 0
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
        getattr(j.type, "value", j.type) == "DRIVER" and j.driver_info and str(j.driver_info.pid) == str(os.getpid())
    )
]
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
    "case": a.case,
    "parents": parents,
    "segment_rows": 273,
    "parent_groups": 6,
    "manifest_sha256": request["manifest_sha256"],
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
