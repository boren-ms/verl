"""Export a verl FSDP2 checkpoint of a loop (shared-layer) student to qwen_hf directories.

Input: ``<step>/actor`` written by the v1 FSDP2 engine: ``model_world_size_<W>_rank_<r>.pt``
(DTensor shards along dim 0, fp32 master weights), ``huggingface/`` (the compact loop config
and remote code) and, for LoRA runs, ``lora_train_meta.json`` (PEFT key names). Full-parameter
runs (no ``lora_train_meta.json``) store plain HF key names.

Steps:
1. Concatenate each tensor's local shards in rank order (FSDP2 shards with ``torch.chunk``,
   so the last nonempty shard is short and unpadded in the saved state).
2. LoRA: fold every PEFT adapter into its base weight in fp64: ``W + (alpha / r) * B @ A``,
   round once to the teacher's dtype (bf16). Adapters sit on the shared ``model.loop_layers``,
   so the merged weight is what the rollout sync loaded into vLLM during training.
   Full-parameter: round the fp32 master weights once to the teacher's dtype. With
   ``--init`` (the compact starting checkpoint) the report gives each trained weight's
   relative change ``||W - W0|| / ||W0||``.
3. Write ``<out>/compact`` (loop config, ``loop_layers`` + ``loop_delta``) and
   ``<out>/materialized``: plain per-depth ``model.layers.<d>`` via ``materialize_loop_state``
   (per-depth ``loop_delta`` merged for R2), with the teacher's config and key set, so the
   standard eval/vLLM path loads it like the teacher.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch
from hf_qwen35_audio.loop import materialize_loop_state
from safetensors import safe_open
from safetensors.torch import save_file

_PEFT_PREFIX = "base_model.model."
_ADAPTER = re.compile(r"^(?P<module>.+)\.lora_(?P<kind>[AB])\.default\.weight$")


def load_full_state(actor: Path, world_size: int) -> dict[str, torch.Tensor]:
    shards = [
        torch.load(
            actor / f"model_world_size_{world_size}_rank_{rank}.pt", map_location="cpu", weights_only=False, mmap=True
        )
        for rank in range(world_size)
    ]
    full = {}
    for name, value in shards[0].items():
        if hasattr(value, "to_local"):
            parts = [shard[name].to_local() for shard in shards]
            tensor = torch.cat([part for part in parts if part.numel() > 0 or part.dim() == 0], dim=0)
            if tuple(tensor.shape) != tuple(value.shape):
                raise ValueError(f"{name}: shards concatenate to {tuple(tensor.shape)}, expected {tuple(value.shape)}")
        else:
            tensor = value
        full[name] = tensor
    return full


def merge_adapters(full: dict[str, torch.Tensor], scale: float, dtype: torch.dtype) -> tuple[dict, dict]:
    adapters: dict[str, dict[str, torch.Tensor]] = {}
    base: dict[str, torch.Tensor] = {}
    for name, tensor in full.items():
        if not name.startswith(_PEFT_PREFIX):
            raise ValueError(f"unexpected key {name}")
        name = name[len(_PEFT_PREFIX) :]
        match = _ADAPTER.match(name)
        if match:
            adapters.setdefault(match["module"], {})[match["kind"]] = tensor
        else:
            base[name.replace(".base_layer.", ".")] = tensor
    report = {"adapters": len(adapters), "scale": scale, "delta_rel_norm_mean": 0.0}
    rel = []
    for module, pair in adapters.items():
        key = module + ".weight"
        weight = base[key].double()
        delta = scale * (pair["B"].double() @ pair["A"].double())
        rel.append(float(delta.norm() / weight.norm()))
        base[key] = (weight + delta).to(dtype)
    report["delta_rel_norm_mean"] = sum(rel) / max(1, len(rel))
    report["delta_rel_norm_max"] = max(rel, default=0.0)
    for name, tensor in base.items():
        if ".loop_delta." in name:
            base[name] = tensor.float()  # delta factors merge in fp32 inside materialize_loop_state
        elif tensor.is_floating_point() and tensor.dtype != dtype:
            base[name] = tensor.to(dtype)
    return base, report


def cast_full(
    full: dict[str, torch.Tensor], dtype: torch.dtype, init: Path | None, loop_config: dict | None = None
) -> tuple[dict, dict]:
    """Full-parameter checkpoint: plain HF names, fp32 master weights rounded once to ``dtype``.

    With ``init`` (the compact starting checkpoint: same ``loop_config``, key set and shapes),
    report each loop weight's relative change and fail if anything outside loop_layers changed.
    """
    base: dict[str, torch.Tensor] = {}
    for name, tensor in full.items():
        if name.startswith(_PEFT_PREFIX) or ".lora_" in name:
            raise ValueError(f"unexpected PEFT key {name} in a checkpoint without lora_train_meta.json")
        if ".loop_delta." in name:
            base[name] = tensor.float()
        elif tensor.is_floating_point() and tensor.dtype != dtype:
            base[name] = tensor.to(dtype)
        else:
            base[name] = tensor
    report = {"adapters": 0}
    if init is not None:
        files = sorted(init.glob("*.safetensors"))
        if not files:
            raise ValueError(f"--init {init} has no safetensors weights")
        init_config = json.loads((init / "config.json").read_text()).get("loop_config")
        if init_config != loop_config:
            raise ValueError(f"--init loop_config {init_config} differs from the checkpoint's {loop_config}")
        init_shapes = {}
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    init_shapes[key] = tuple(reader.get_slice(key).get_shape())
        # The HF class does not build mtp.* (and ignores it on load), so a compact init built from
        # a teacher with MTP has those keys while the trained checkpoint does not: skip only them.
        skipped = sorted(key for key in set(init_shapes) - set(full) if key.startswith("mtp."))
        for key in skipped:
            del init_shapes[key]
        if set(init_shapes) != set(full):
            missing, extra = sorted(set(full) - set(init_shapes)), sorted(set(init_shapes) - set(full))
            raise ValueError(f"--init keys differ from the checkpoint: missing {missing[:5]} extra {extra[:5]}")
        report["init_skipped_mtp_tensors"] = len(skipped)
        for key, shape in init_shapes.items():
            if tuple(full[key].shape) != shape:
                raise ValueError(f"{key}: checkpoint shape {tuple(full[key].shape)} vs --init {shape}")
        rel, unchanged = {}, 0
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    if key not in init_shapes:
                        continue  # mtp.*, skipped above
                    before = reader.get_tensor(key).double()
                    change = float((full[key].double() - before).norm() / before.norm().clamp_min(1e-30))
                    if change == 0.0:
                        unchanged += 1
                    elif ".loop_layers." in key:
                        rel[key] = change
                    else:
                        raise ValueError(f"{key} changed ({change:.3g}) but only loop_layers train")
        report["init_unchanged_tensors"] = unchanged
        report["loop_rel_change_tensors"] = len(rel)
        report["loop_rel_change_mean"] = sum(rel.values()) / max(1, len(rel))
        report["loop_rel_change_max"] = max(rel.values(), default=0.0)
    return base, report


def teacher_layout(teacher: Path) -> tuple[dict, dict[str, tuple]]:
    keys = {}
    for path in sorted(teacher.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                sl = reader.get_slice(key)
                keys[key] = (tuple(sl.get_shape()), sl.get_dtype())
    return json.loads((teacher / "config.json").read_text()), keys


def write_dir(source_files: Path, output: Path, state: dict[str, torch.Tensor], config: dict) -> str:
    output.mkdir(parents=True, exist_ok=False)
    for source in source_files.iterdir():
        if source.is_file() and source.name != "config.json" and not source.name.endswith(".safetensors"):
            if source.name != "model.safetensors.index.json":
                shutil.copy2(source, output / source.name)
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    seen, owned = set(), {}
    for key, value in state.items():
        value = value.contiguous()
        if value.data_ptr() in seen:
            value = value.clone()
        seen.add(value.data_ptr())
        owned[key] = value
    save_file(owned, output / "model.safetensors", metadata={"format": "pt"})
    digest = hashlib.sha256()
    with open(output / "model.safetensors", "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True, type=Path, help="<checkpoint>/global_step_<n>/actor")
    parser.add_argument(
        "--teacher", required=True, type=Path, help="teacher qwen_hf (config, key set, non-weight files)"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--init", type=Path, default=None, help="full-parameter runs: compact starting qwen_hf, for the change report"
    )
    args = parser.parse_args()

    fsdp = json.loads((args.actor / "fsdp_config.json").read_text())
    meta_path = args.actor / "lora_train_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    hf_dir = args.actor / "huggingface"
    loop_config = json.loads((hf_dir / "config.json").read_text()).get("loop_config")
    if not loop_config:
        raise ValueError("checkpoint config has no loop section")
    teacher_config, teacher_keys = teacher_layout(args.teacher)
    dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[
        next(d for k, (_, d) in teacher_keys.items() if k.endswith("embed_tokens.weight"))
    ]

    full = load_full_state(args.actor, int(fsdp["world_size"]))
    if meta is not None:
        compact, report = merge_adapters(full, float(meta["lora_alpha"]) / float(meta["r"]), dtype)
    else:
        compact, report = cast_full(full, dtype, args.init, loop_config)
    del full
    report.update(world_size=fsdp["world_size"], lora=meta, loop_config=loop_config, tensors_compact=len(compact))
    report["compact_sha256"] = write_dir(
        hf_dir, args.out / "compact", compact, json.loads((hf_dir / "config.json").read_text())
    )

    materialized = dict(materialize_loop_state(compact.items(), loop_config))
    materialized = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in materialized.items()}
    missing = sorted(set(teacher_keys) - set(materialized))
    # The HF class does not build mtp.* (vLLM skips it too), so training never saw it: copy the
    # teacher's tensors unchanged to keep the export a complete copy of the teacher's layout.
    copied = [key for key in missing if key.startswith("mtp.")]
    for path in sorted(args.teacher.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in set(copied) & set(reader.keys()):
                materialized[key] = reader.get_tensor(key)
    report["mtp_copied_from_teacher"] = len(copied)
    missing = sorted(set(teacher_keys) - set(materialized))
    extra = sorted(set(materialized) - set(teacher_keys))
    if missing or extra:
        raise ValueError(f"materialized keys differ from the teacher: missing {missing[:5]} extra {extra[:5]}")
    for key, (shape, _) in teacher_keys.items():
        if tuple(materialized[key].shape) != shape:
            raise ValueError(f"{key}: shape {tuple(materialized[key].shape)} vs teacher {shape}")
    report["tensors_materialized"] = len(materialized)
    report["materialized_sha256"] = write_dir(args.teacher, args.out / "materialized", materialized, teacher_config)
    (args.out / "export.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
