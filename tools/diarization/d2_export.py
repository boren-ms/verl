"""在 CPU 复用 v2 的 LoRA 合并导出，适配 native SFT checkpoint 布局。"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def main(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) != 19:
        raise ValueError("Export must run CPU-only at nice 19")
    step = int(args.checkpoint.name.removeprefix("global_step_"))
    tracker = args.checkpoint.parent / "latest_checkpointed_iteration.txt"
    if not tracker.is_file() or int(tracker.read_text()) < step:
        raise ValueError("Checkpoint publication barrier missing")
    for prefix in ("model", "optim", "extra_state"):
        if len(list(args.checkpoint.glob(f"{prefix}_world_size_8_rank_*.pt"))) != 8:
            raise ValueError(f"Incomplete checkpoint {prefix} shards")
    if len(list(args.checkpoint.glob("data_*.pt"))) != 8:
        raise ValueError("Incomplete per-rank DataLoader state")
    metadata = json.loads((args.checkpoint / "lora_train_meta.json").read_text())
    if metadata["r"] != 64 or metadata["lora_alpha"] != 128:
        raise ValueError("LoRA rank/alpha differs from v2")
    if args.output.exists():
        raise FileExistsError("Existing export requires explicit inspection")
    from vibevoice_asr.moss.rl_export import main as export

    with tempfile.TemporaryDirectory(prefix="d2-cpu-export-") as temporary:
        actor = Path(temporary) / "actor"
        actor.mkdir()
        for source in args.checkpoint.iterdir():
            if source.name == "huggingface":
                shutil.copytree(source, actor / source.name)
            else:
                (actor / source.name).symlink_to(source.resolve(), target_is_directory=source.is_dir())
        hf = actor / "huggingface"
        if not (hf / "config.json").is_file():
            raise ValueError("Checkpoint has no HuggingFace config")
        for source in args.model.iterdir():
            if (
                source.is_file()
                and not (hf / source.name).exists()
                and not source.name.endswith(".safetensors")
                and source.name not in ("model.safetensors.index.json", "SHA256SUMS")
            ):
                shutil.copy2(source, hf / source.name)
        config = json.loads((hf / "config.json").read_text())
        config["attn_implementation"] = "eager"
        (hf / "config.json").write_text(json.dumps(config))
        export([temporary, str(args.model), str(args.output)])
    receipt = json.loads((args.output / "p3v3_export.json").read_text())
    receipt.update(
        checkpoint=str(args.checkpoint),
        step=step,
        checkpoint_metadata=metadata,
        exporter_sha256=hashlib.sha256(
            Path(__import__("vibevoice_asr.moss.rl_export", fromlist=["__file__"]).__file__).read_bytes()
        ).hexdigest(),
    )
    (args.output / "d2-export-complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
