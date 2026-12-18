"""How far did S-E move the audio encoder/projector? (CPU, offline)

Reassembles the FSDP2 Shard(0) local tensors of every ``embed_tokens_extend.(encoder|audio_projection)``
parameter from the actor checkpoint, compares them with the seed weights, and writes the trained
embedding state (HF names) so ``encoder_distance.py --embedding-state`` can redo the clean/noisy
feature distances with the trained encoder.

Usage (nice 19, one shard file in memory at a time)::

    python reports/ls_clean_teacher_opd/encoder_delta.py --actor <ckpt>/global_step_400/actor \
        --seed <seed qwen_hf dir> --output /tmp/ls-opd/se400_embedding.pt --json /tmp/ls-opd/se400_delta.json
"""

import argparse
import gc
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

PATTERN = re.compile(r"(?:^|\.)model\.embed_tokens_extend\.((?:encoder|audio_projection)\..*)$")


def hf_name(name):
    match = PATTERN.search(name.replace(".base_layer", ""))
    return f"model.embed_tokens_extend.{match.group(1)}" if match else None


def local(tensor):
    return tensor._local_tensor if hasattr(tensor, "_local_tensor") else tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(8)

    pieces = defaultdict(list)
    for rank in range(arguments.world_size):
        path = arguments.actor / f"model_world_size_{arguments.world_size}_rank_{rank}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        for name, tensor in state.items():
            key = hf_name(name)
            if key is not None:
                pieces[key].append(local(tensor).detach().float().clone())
        del state
        gc.collect()
    trained = {name: torch.cat(parts, dim=0) if parts[0].dim() else parts[0] for name, parts in pieces.items()}
    assert trained, "no encoder/projector parameters found"

    seed = {}
    for file in sorted(arguments.seed.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as handle:
            for name in handle.keys():
                if name in trained:
                    seed[name] = handle.get_tensor(name).float()
    missing = sorted(set(trained) - set(seed))
    assert not missing, f"seed lacks {missing[:5]}"

    groups = defaultdict(lambda: [0.0, 0.0, 0])
    per_param = {}
    for name, value in trained.items():
        reference = seed[name]
        assert value.shape == reference.shape, (name, value.shape, reference.shape)
        delta = (value - reference).pow(2).sum().item()
        norm = reference.pow(2).sum().item()
        group = "encoder" if ".encoder." in name else "audio_projection"
        for key in (group, "total"):
            groups[key][0] += delta
            groups[key][1] += norm
            groups[key][2] += value.numel()
        per_param[name] = (delta**0.5) / max(norm**0.5, 1e-12)
    summary = {
        key: {"rel_change": (d**0.5) / (n**0.5), "delta_norm": d**0.5, "norm": n**0.5, "numel": count}
        for key, (d, n, count) in groups.items()
    }
    ranked = sorted(per_param.items(), key=lambda item: -item[1])
    result = {
        "actor": str(arguments.actor),
        "groups": summary,
        "largest_param_rel_change": ranked[:10],
        "smallest_param_rel_change": ranked[-5:],
        "params": len(trained),
    }
    arguments.json.write_text(json.dumps(result, indent=2) + "\n")
    torch.save({name: value.to(torch.bfloat16) for name, value in trained.items()}, arguments.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
