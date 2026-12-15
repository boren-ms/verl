"""研究线：仅导出无 sc23 组第1367步，核验与旧 v2d_eurs E7 相同格式。"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import blobfile as bf
from safetensors.torch import save_file
import torch


JOB = "remax_2611s3a_org_only_v2d_eurs_domain_segalign_20261214"
PREFIX = "az://orngwus2cresco/data/boren/outputs/v2611"
REFERENCE = PREFIX + "/longform_asr/v2d_eurs_step1400_hf"
CONVERTER = Path("plugins/qwen35_audio/src/hf_qwen35_audio/convert_verl_to_pt.py").resolve()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def header(uri):
    with bf.BlobFile(uri, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    return {key: (value["dtype"], value["shape"]) for key, value in tensors.items()}


def main():
    torch.set_num_threads(2)
    with bf.BlobFile(REFERENCE + "/export_proof.json") as stream:
        reference = json.load(stream)
    assert sha256(CONVERTER) == reference["converter_sha256"]
    checkpoint = f"{PREFIX}/{JOB}/global_step_1367"
    destination = checkpoint + "/hf_export_e7"
    work = Path("/root/sc23-ablation-nosc23/export-1367")
    actor, output = work / "actor", work / "hf"
    actor.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    files = [f"model_world_size_8_rank_{rank}.pt" for rank in range(8)] + ["lora_train_meta.json", "fsdp_config.json"]
    for name in files:
        source, local = checkpoint + "/actor/" + name, actor / name
        assert bf.stat(source).size > 0
        if not local.exists() or local.stat().st_size != bf.stat(source).size:
            bf.copy(source, str(local), overwrite=True)
    metadata = json.loads((actor / "lora_train_meta.json").read_text())
    assert metadata["r"] == 320 and metadata["lora_alpha"] == 640
    raw = work / "model.pt"
    subprocess.run([sys.executable, str(CONVERTER), "--input", str(actor), "--output", str(raw),
                    "--match-lora-merged", "--lora-alpha", "640", "--lora-rank", "320", "--workers", "2"], check=True)
    state = torch.load(raw, map_location="cpu", weights_only=True)
    state = state.get("module", state)
    tensors = {}
    for key, value in state.items():
        assert "lora_" not in key
        name = key.replace(".base_layer.", ".")
        assert name not in tensors
        tensors[name] = value.contiguous()
    save_file(tensors, output / "model.safetensors", metadata={"format": "pt"})
    assert header(str(output / "model.safetensors")) == header(REFERENCE + "/model.safetensors")
    assets = []
    for asset in reference["assets"]:
        name = asset["relative"]
        source = reference["base_model_uri"].rstrip("/") + "/" + name
        (output / name).parent.mkdir(parents=True, exist_ok=True)
        bf.copy(source, str(output / name), overwrite=True)
        assert sha256(output / name) == asset["sha256"]
        assets.append({"relative": name, "source": source, "sha256": asset["sha256"]})
    receipt = {"研究线": "sc23-ablation", "checkpoint": checkpoint, "export_uri": destination,
               "world_size": 8, "lora_rank": 320, "lora_alpha": 640,
               "base": reference["base_model_uri"], "converter_sha256": sha256(CONVERTER),
               "model_sha256": sha256(output / "model.safetensors"), "tensor_count": len(tensors),
               "keys_shapes_dtypes_match_e7": True, "assets": assets,
               "verified_utc": datetime.now(timezone.utc).isoformat()}
    for local in sorted(output.rglob("*")):
        if local.is_file() and local.name != "export_verified.json":
            target = destination + "/" + local.relative_to(output).as_posix()
            bf.copy(str(local), target, overwrite=True)
            assert bf.stat(target).size == local.stat().st_size
    assert header(destination + "/model.safetensors") == header(str(output / "model.safetensors"))
    (output / "export_verified.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    bf.copy(str(output / "export_verified.json"), destination + "/export_verified.json", overwrite=True)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
