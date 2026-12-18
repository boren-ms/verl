"""Build R-series (shared-layer loop) checkpoints from a 32-layer Qwen3.5-Audio teacher.

For every shared-weight init (avg / first / second) this writes:

* ``<out>/<variant>/qwen_hf``: the compact loop checkpoint (``model.loop_layers.*``,
  ``config.loop_config``) that the HF model trains and runs as a loop;
* ``<out>/<variant>/materialized``: the same model expanded to plain per-depth
  ``model.layers.<d>.*`` (no ``loop_config``), which the unchanged HF/vLLM eval loads.

Variants are ``R1-<init>`` (pure sharing) and ``R2-<init>`` (plus per-depth LoRA of
``--rank`` initialized from the truncated SVD of ``W_depth - W_shared``). A
``construction.json`` receipt per variant records parameter counts by part, the SVD
energy kept per projection and the PST build time.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from hf_qwen35_audio.loop import (
    LOOP_DELTA_TARGETS,
    compact_loop_state,
    materialize_loop_state,
    paired_group_depth_map,
)
from safetensors import safe_open
from safetensors.torch import save_file

PST = ZoneInfo("America/Los_Angeles")


def part_of(name: str) -> str:
    if name.startswith(("model.layers.", "model.loop_layers.")):
        return "decoder_layers"
    if name.startswith("model.embed_tokens_extend."):
        return "encoder_and_projection"
    if name == "model.embed_tokens.weight":
        return "embedding"
    if name == "lm_head.weight":
        return "lm_head"
    return "other"


def count_parts(state: dict[str, torch.Tensor]) -> dict[str, int]:
    parts = {"decoder_layers": 0, "embedding": 0, "lm_head": 0, "encoder_and_projection": 0, "other": 0}
    for name, tensor in state.items():
        parts[part_of(name)] += tensor.numel()
    parts["total"] = sum(parts.values())
    return parts


def load_state(directory: Path) -> dict[str, torch.Tensor]:
    state = {}
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                state[key] = reader.get_tensor(key)
    return state


def write_checkpoint(teacher: Path, output: Path, state: dict[str, torch.Tensor], config: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for source in teacher.iterdir():
        if source.is_file() and source.name != "config.json" and not source.name.endswith(".safetensors"):
            if source.name == "model.safetensors.index.json":
                continue
            shutil.copy2(source, output / source.name)
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    # Materialized depths alias their physical tensors; safetensors needs owned storage.
    seen, owned = set(), {}
    for key, value in state.items():
        value = value.contiguous()
        if value.data_ptr() in seen:
            value = value.clone()
        seen.add(value.data_ptr())
        owned[key] = value
    save_file(owned, output / "model.safetensors", metadata={"format": "pt"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="local 32-layer qwen_hf directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--init", action="append", choices=("avg", "first", "second"))
    parser.add_argument("--series", action="append", choices=("R1", "R2"))
    parser.add_argument("--no-materialized", action="store_true")
    parser.add_argument("--svd-device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    teacher_config = json.loads((args.teacher / "config.json").read_text())
    expected = ["linear_attention"] * 3 + ["full_attention"]
    if teacher_config["num_hidden_layers"] != 32 or teacher_config["layer_types"] != expected * 8:
        raise ValueError("teacher is not the expected 32-layer [GDN x3, full] x 8 model")
    full = load_state(args.teacher)
    counts = {"teacher": count_parts(full)}
    d16 = {k: v for k, v in full.items() if not k.startswith("model.layers.") or int(k.split(".")[2]) < 16}
    counts["D16"] = count_parts(d16)
    del d16

    for series in args.series or ("R1", "R2"):
        rank = 0 if series == "R1" else args.rank
        loop_config = {
            "depth_map": paired_group_depth_map(32),
            "depth_lora_rank": rank,
            "depth_lora_targets": list(LOOP_DELTA_TARGETS) if rank else [],
        }
        for init in args.init or ("avg", "first", "second"):
            variant = f"{series}-{init}"
            started = datetime.now(PST)
            svd_report: dict = {}
            compact = compact_loop_state(full, loop_config, init=init, svd_device=args.svd_device, report=svd_report)
            config = dict(teacher_config, loop_config=loop_config)
            write_checkpoint(args.teacher, args.out / variant / "qwen_hf", compact, config)
            receipt = {
                "variant": variant,
                "init": init,
                "loop_config": loop_config,
                "started_pst": started.isoformat(),
                "params_by_part": count_parts(compact),
                "tensor_count": len(compact),
                "reference_params_by_part": counts,
            }
            if not args.no_materialized:
                materialized = dict(materialize_loop_state(compact.items(), loop_config))
                if set(materialized) != set(full):
                    raise ValueError(f"{variant}: materialized keys differ from the teacher's")
                write_checkpoint(args.teacher, args.out / variant / "materialized", materialized, teacher_config)
                # Relative Frobenius error of each depth vs. the original layer (target weights only).
                errors = {}
                for name, tensor in materialized.items():
                    if name.startswith("model.layers.") and tensor.dim() == 2:
                        reference = full[name].float()
                        norm = float(reference.norm())
                        if norm > 0:
                            errors[name] = float((tensor.float() - reference).norm()) / norm
                receipt["materialized_rel_error_mean"] = sum(errors.values()) / max(1, len(errors))
                receipt["materialized_rel_error_max"] = max(errors.values()) if errors else 0.0
                del materialized
            if svd_report:
                kept = [entry["energy_kept"] for entries in svd_report.values() for entry in entries]
                nonzero = [e for entries in svd_report.values() for e in entries if e["delta_fro"] > 0]
                receipt["svd_energy_kept_mean"] = sum(kept) / len(kept)
                receipt["svd_energy_kept_min_nonzero"] = min(e["energy_kept"] for e in nonzero) if nonzero else None
                receipt["svd"] = svd_report
            receipt["finished_pst"] = datetime.now(PST).isoformat()
            (args.out / variant / "construction.json").write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
            )
            print(
                json.dumps({k: v for k, v in receipt.items() if k not in ("svd", "reference_params_by_part")}),
                flush=True,
            )
            del compact
    (args.out / "param_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
