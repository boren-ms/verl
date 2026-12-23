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
"""Audit source, native occupancy, production data/model loaders; submit one unique eval."""

import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from request import REQUEST

ROOT = Path(__file__).resolve().parents[4]
case = REQUEST["cases"][sys.argv[1]]
OUT = Path("/tmp") / ("shortchunks_" + case["experiment_name"])
OUT.mkdir(exist_ok=True)


def emit(phase, **values):
    d = {"phase": phase, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **values}
    (OUT / "status.json").write_text(json.dumps(d, indent=2, default=str) + "\n")
    print("PREFLIGHT_PHASE=" + json.dumps(d, default=str), flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import blobfile as bf
    import ray
    from ray.job_submission import JobSubmissionClient
    from ray.util.placement_group import placement_group_table

    emit("NATIVE_OCCUPANCY")
    assert subprocess.check_output(["git", "merge-base", "--is-ancestor", REQUEST["expected_revision"], "HEAD"]) == b""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", lambda x: eval(x, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(
        config_dir=str(ROOT / "plugins/phimm/src/recipe/phimm/config/v2611_dev/eval"), version_base=None
    ):
        cfg = compose(config_name=case["config_name"], overrides=case["overrides"])
    OmegaConf.resolve(cfg)
    (OUT / "effective_config.yaml").write_text(OmegaConf.to_yaml(cfg))
    assert (
        cfg.trainer.val_only
        and cfg.trainer.nnodes == 1
        and cfg.trainer.n_gpus_per_node == 8
        and cfg.trainer.resume_mode == "disable"
    )
    assert (
        cfg.actor_rollout_ref.model.lora_rank == 0
        and cfg.data.max_audio_dur is None
        and cfg.actor_rollout_ref.model.path == case["model_uri"]
    )
    if case["chain_size"] is None:
        assert not cfg.asr.context_aware.enable and cfg.asr.context_aware.validation_source is None
    else:
        assert (
            cfg.asr.context_aware.enable
            and cfg.asr.context_aware.validation_source == "generated"
            and cfg.asr.context_aware.mode == "text"
            and cfg.asr.context_aware.max_history == 2
            and cfg.asr.context_aware.chain_size == case["chain_size"]
        )
    ray.init(address="auto", log_to_driver=False)
    try:
        address = "http://" + ray._private.worker.global_worker.node.address_info["webui_url"]
        cl = JobSubmissionClient(address)
        jobs = cl.list_jobs()
        exact = [j for j in jobs if j.submission_id == case["submission_id"]]
        if exact:
            emit("EXISTING_SUBMISSION_NO_RESUBMIT", status=str(exact[0].status), entrypoint=exact[0].entrypoint)
            return
        active = [
            j
            for j in jobs
            if str(j.status) in ("RUNNING", "PENDING")
            and not (
                getattr(j.type, "value", str(j.type)) == "DRIVER"
                and j.driver_info
                and str(j.driver_info.pid) == str(os.getpid())
            )
        ]
        assert not active, active
        nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0]
        assert len(nodes) == 1 and nodes[0]["Resources"]["GPU"] == 8, nodes
        pg = placement_group_table()
        assert not any(v.get("state") not in ("REMOVED", "DEAD") for v in pg.values()), pg
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True
        )
        assert not apps.strip(), apps
        gpus = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"], text=True
        )
        assert len(gpus.strip().splitlines()) == 8, gpus
        occupancy = {
            "ray_nodes": nodes,
            "placements": pg,
            "jobs": [{"submission_id": j.submission_id, "status": str(j.status), "type": str(j.type)} for j in jobs],
            "gpu": gpus,
            "gpu_apps": apps,
            "processes": subprocess.check_output(["ps", "-eo", "pid,ppid,etime,args"], text=True),
        }
        (OUT / "occupancy.json").write_text(json.dumps(occupancy, indent=2, default=str))
    finally:
        ray.shutdown()
    emit("PRODUCTION_DATA_LOADER")
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.utils.audio import load_audio

    audit = json.loads(
        (ROOT / f"plugins/phimm/data_manifests/openlong_hard_chunk_{case['chunk_seconds']}s_v1.json").read_text()
    )
    manifest_checks = {}
    for ds, a in audit["datasets"].items():
        with bf.BlobFile(a["manifest"], "rb") as f:
            b = f.read()
        assert hashlib.sha256(b).hexdigest() == a["manifest_sha256"], ds
        manifest_checks[ds] = {"manifest": a["manifest"], "sha256": a["manifest_sha256"]}
    data = ASRDataset(cfg.data.val_files, None, cfg.data)
    counts = collections.defaultdict(lambda: {"parents": 0, "segments": 0, "references": []})
    samples = {}
    for i in range(len(data)):
        row = data[i]
        ds = row["data_source"]
        segments = expand_segments(row)
        c = counts[ds]
        c["parents"] += 1
        c["segments"] += len(segments)
        ref = row["reward_model"]["ground_truth"]
        assert isinstance(ref, str) and ref
        c["references"].append(ref)
        if ds not in samples:
            wave, sr = load_audio(segments[0], None)
            assert len(wave) > 0 and sr > 0
            samples[ds] = {
                "samples": len(wave),
                "sample_rate": sr,
                "duration_seconds": len(wave) / sr,
                "audio_path": str(segments[0].get("audio_path")),
            }
            assert abs(len(wave) / sr - case["chunk_seconds"]) < 0.05
    assert set(counts) == set(audit["datasets"])
    for ds, c in counts.items():
        assert (
            c["parents"] == audit["datasets"][ds]["parents"] and c["segments"] == audit["datasets"][ds]["segments"]
        ), (ds, c["parents"], c["segments"])
        c["reference_sha256"] = hashlib.sha256(json.dumps(c.pop("references"), ensure_ascii=False).encode()).hexdigest()
    inventory = {"corpora": dict(counts), "zip_samples": samples, "manifest_checks": manifest_checks}
    (OUT / "production_inventory.json").write_text(json.dumps(inventory, indent=2))
    emit("MODEL_CACHE_AND_VERIFY")
    from safetensors import safe_open
    from transformers import AutoConfig

    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.fs import copy_to_local

    model = Path(copy_to_local(case["model_uri"]))
    files = list(model.glob("*.safetensors"))
    assert files, "No full safetensors"
    assert not list(model.glob("adapter*")), "Unexpected adapters"
    keys = set()
    for p in files:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            names = set(f.keys())
            assert not keys.intersection(names), "tensor collision"
            assert not any("lora_" in n or "adapter" in n for n in names), "Unmerged adapter"
            keys.update(names)
    assert len(keys) > 500
    if case["chain_size"] is not None:
        with bf.BlobFile(case["model_uri"] + "/export_proof.json", "r") as f:
            proof = json.load(f)
        assert proof["checkpoint_step"] == 2082 and proof["lora_rank"] == 320 and proof["lora_alpha"] == 640
        for receipt in REQUEST["final_export_files"]:
            p = model / receipt["path"].rsplit("/", 1)[1]
            assert p.stat().st_size == receipt["size_bytes"] and sha(p) == receipt["sha256"], str(p)
    config = AutoConfig.from_pretrained(str(model), trust_remote_code=True)
    tokenizer = hf_tokenizer(str(model), trust_remote_code=True)
    processor = hf_processor(str(model), trust_remote_code=True)
    assert processor is not None and len(tokenizer) > 0
    (OUT / "model_verification.json").write_text(
        json.dumps(
            {
                "model_uri": case["model_uri"],
                "cache_path": str(model),
                "tensor_count": len(keys),
                "safetensors_files": [str(p) for p in files],
                "config_class": type(config).__name__,
                "tokenizer_class": type(tokenizer).__name__,
                "processor_class": type(processor).__name__,
                "weight_sha256": {p.name: sha(p) for p in files},
            },
            indent=2,
        )
    )
    emit("PREFLIGHT_PASSED")
    # Re-run occupancy immediately before the one unique submission, after slow downloads.
    ray.init(address="auto", log_to_driver=False)
    try:
        cl = JobSubmissionClient("http://" + ray._private.worker.global_worker.node.address_info["webui_url"])
        jobs = cl.list_jobs()
        assert not any(j.submission_id == case["submission_id"] for j in jobs), "Submission appeared during preflight"
        active = [
            j
            for j in jobs
            if str(j.status) in ("RUNNING", "PENDING")
            and not (
                getattr(j.type, "value", str(j.type)) == "DRIVER"
                and j.driver_info
                and str(j.driver_info.pid) == str(os.getpid())
            )
        ]
        assert not active, active
        assert not subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip()
        assert not any(v.get("state") not in ("REMOVED", "DEAD") for v in placement_group_table().values())
    finally:
        ray.shutdown()
    emit("SUBMITTING")
    cmd = [
        "python",
        "plugins/phimm/submit.py",
        "--submission-id",
        case["submission_id"],
        "--evaluate",
        "--config-path",
        "config/v2611_dev/eval",
        "--config-name",
        case["config_name"],
        *case["overrides"],
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT / "submission.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    emit("SUBMITTED", submission_id=case["submission_id"], submit_output=result.stdout)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        emit("PREFLIGHT_OR_SUBMIT_FAILED", traceback=traceback.format_exc())
        raise
