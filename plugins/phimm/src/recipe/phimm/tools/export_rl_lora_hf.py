"""Export one RL LoRA actor checkpoint (blob) to a merged HF directory and upload it.

Reads ``<checkpoint>/actor`` read-only through the repository converter with a
local cache, merges LoRA (``--match-lora-merged``), writes ``model.safetensors``
with ``.base_layer.`` removed, copies non-weight assets from the producer's base
model, verifies loadability and uploads with SHA256 read-back. Mirrors the
2611s3a ``hf_export`` layout used by earlier OpenASR evaluations.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import blobfile as bf

ASSETS = ["audio_embedding.py", "cascade_encoder.py", "config.json", "configuration_qwen3_5_audio.py",
          "flash_encoder.py", "merges.txt", "modeling_qwen3_5_audio.py", "preprocessor_config.json",
          "processing_qwen3_5_audio.py", "tokenizer.json", "tokenizer_config.json", "verify_hf_model.py",
          "vocab.json"]
REPO = pathlib.Path(__file__).resolve().parents[6]
CONVERTER = REPO / "plugins/qwen35_audio/src/hf_qwen35_audio/convert_verl_to_pt.py"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="az://.../global_step_<N>")
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora-rank", type=int, required=True)
    parser.add_argument("--lora-alpha", type=int, required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    actor = args.checkpoint.rstrip("/") + "/actor"
    base = args.base_model.rstrip("/") + "/"
    work = pathlib.Path(args.work_dir)
    hf = work / "hf"
    hf.mkdir(parents=True, exist_ok=True)

    with bf.BlobFile(f"{actor}/lora_train_meta.json", "r") as f:
        meta = json.load(f)
    with bf.BlobFile(f"{actor}/fsdp_config.json", "r") as f:
        world = int(json.load(f)["world_size"])
    if (int(meta["r"]), int(meta["lora_alpha"])) != (args.lora_rank, args.lora_alpha):
        raise SystemExit(f"LoRA meta {meta} != expected rank/alpha {args.lora_rank}/{args.lora_alpha}")
    shards = [f"{actor}/model_world_size_{world}_rank_{r}.pt" for r in range(world)]
    sizes = {s: bf.stat(s).size for s in shards}
    if any(size <= 0 for size in sizes.values()):
        raise SystemExit("incomplete model shards")
    dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    snapshot = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()

    pt = work / "model.pt"
    command = [sys.executable, str(CONVERTER), "--input", actor, "--output", str(pt),
               "--local-cache", str(work / "shards"), "--match-lora-merged",
               "--lora-alpha", str(args.lora_alpha), "--lora-rank", str(args.lora_rank),
               "--workers", str(args.workers)]
    if not pt.exists():
        subprocess.run(command, check=True)
    state = torch.load(pt, map_location="cpu", weights_only=False)
    state = state.get("module", state)
    tensors = {}
    for key, value in state.items():
        if "lora_" in key:
            raise SystemExit(f"adapter tensor remains: {key}")
        clean = key.replace(".base_layer.", ".")
        if clean in tensors:
            raise SystemExit(f"key collision: {clean}")
        tensors[clean] = value.contiguous()
    del state

    assets = []
    for asset in ASSETS:
        bf.copy(base + asset, str(hf / asset), overwrite=True)
        assets.append({"source": base + asset, "relative": asset, "sha256": sha256(hf / asset)})
    save_file(tensors, str(hf / "model.safetensors"), metadata={"format": "pt"})
    with safe_open(str(hf / "model.safetensors"), "pt") as reader:
        keys = list(reader.keys())
        shapes = {k: list(reader.get_slice(k).get_shape()) for k in keys}
    if len(keys) != len(tensors) or any(shapes[k] != list(tensors[k].shape) for k in keys):
        raise SystemExit("safetensors read-back mismatch")

    sys.path.insert(0, str(REPO / "plugins/qwen35_audio/src"))
    from hf_qwen35_audio import register_hf_audio_model
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    register_hf_audio_model()
    config = AutoConfig.from_pretrained(hf, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(hf, trust_remote_code=True)
    proof = {
        "checkpoint_uri": actor, "shard_sizes": sizes, "base_model_uri": base, "source_snapshot": snapshot,
        "source_dirty": dirty, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha, "world_size": world,
        "converter_sha256": sha256(CONVERTER), "command": command, "tensor_count": len(keys),
        "no_adapters": True, "no_key_collisions": True, "assets": assets,
        "config_class": type(config).__name__, "tokenizer_class": type(tokenizer).__name__,
        "processor_class": type(processor).__name__, "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    (hf / "export_proof.json").write_text(json.dumps(proof, indent=2))
    uploaded = []
    out = args.output_uri.rstrip("/")
    for path in sorted(hf.iterdir()):
        target = f"{out}/{path.name}"
        bf.copy(str(path), target, overwrite=True)
        uploaded.append({"path": target, "sha256": sha256(path), "size_bytes": path.stat().st_size})
    for item in uploaded:
        digest = hashlib.sha256()
        with bf.BlobFile(item["path"], "rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                digest.update(block)
        if digest.hexdigest() != item["sha256"]:
            raise SystemExit(f"read-back mismatch {item['path']}")
    completion = {"completed_utc": datetime.now(timezone.utc).isoformat(), "output_uri": out,
                  "uploaded": uploaded, "readback_sha256_verified": True, "export_proof": proof}
    (work / "export_completion.json").write_text(json.dumps(completion, indent=2))
    bf.copy(str(work / "export_completion.json"), f"{out}/export_completion.json", overwrite=True)
    print(json.dumps({k: v for k, v in completion.items() if k != "export_proof"}, indent=2))


if __name__ == "__main__":
    main()
