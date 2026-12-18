"""Shared-layer loop decoder (Relaxed Recursive Transformer) for Qwen3.5-Audio.

A loop checkpoint keeps ``num_hidden_layers`` (the effective depth, e.g. 32) and the
32-entry ``layer_types``, and adds ``config.loop_config``::

    {"depth_map": [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, ...],   # effective depth -> physical layer
     "depth_lora_rank": 256,                              # 0: pure sharing (R1)
     "depth_lora_targets": ["la_qkv", "la_z", ...]}       # keys of LOOP_DELTA_TARGETS

Physical layers are stored as ``model.loop_layers.<p>.*``; the per-depth low-rank
deltas of a physical layer are ``model.loop_layers.<p>.loop_delta.<key>.{A,B}`` with a
leading repeat axis (``A``: [repeats, rank, in], ``B``: [repeats, out, rank]). Depth
``d`` runs physical layer ``depth_map[d]`` with repeat index ``r`` (how many earlier
depths used the same physical layer), its own KV/GDN cache slot ``d``, and adds
``B[r] @ A[r] @ x`` to each targeted projection. ``materialize_loop_state`` expands a
loop state dict into the plain ``model.layers.<d>.*`` layout that vLLM and the
original model load unchanged.
"""

from __future__ import annotations

import copy
import math
import re
import types
from collections import defaultdict
from collections.abc import Iterable, Iterator

import torch
import torch.nn.functional as F
from torch import nn

LOOP_PREFIX = "model.loop_layers."
# Short keys on purpose: none contains a PEFT target name such as ``q_proj``.
LOOP_DELTA_TARGETS = {
    "la_qkv": "linear_attn.in_proj_qkv",
    "la_z": "linear_attn.in_proj_z",
    "la_out": "linear_attn.out_proj",
    "sa_q": "self_attn.q_proj",
    "sa_k": "self_attn.k_proj",
    "sa_v": "self_attn.v_proj",
    "sa_o": "self_attn.o_proj",
    "mlp_gate": "mlp.gate_proj",
    "mlp_up": "mlp.up_proj",
    "mlp_down": "mlp.down_proj",
}
_LOOP_KEY = re.compile(r"^(?P<head>.*?)model\.loop_layers\.(?P<p>\d+)\.(?P<rest>.+)$")


def get_loop_config(config) -> dict | None:
    loop = getattr(config, "loop_config", None)
    return dict(loop) if loop else None


def depth_plan(loop_config: dict) -> list[tuple[int, int]]:
    """``[(physical, repeat)]`` for every effective depth."""
    seen: dict[int, int] = defaultdict(int)
    plan = []
    for physical in loop_config["depth_map"]:
        plan.append((physical, seen[physical]))
        seen[physical] += 1
    return plan


def num_physical_layers(loop_config: dict) -> int:
    physical = sorted(set(loop_config["depth_map"]))
    if physical != list(range(len(physical))):
        raise ValueError(f"loop depth_map must use physical layers 0..P-1, got {physical}")
    return len(physical)


def num_repeats(loop_config: dict) -> int:
    counts = defaultdict(int)
    for physical in loop_config["depth_map"]:
        counts[physical] += 1
    return max(counts.values())


def paired_group_depth_map(num_layers: int = 32, group_size: int = 4, groups_per_share: int = 2) -> list[int]:
    """Groups ``2k`` and ``2k+1`` share physical group ``k`` (the D16 pairing)."""
    depth_map = []
    for depth in range(num_layers):
        group, position = divmod(depth, group_size)
        depth_map.append((group // groups_per_share) * group_size + position)
    return depth_map


def _module_at(layer: nn.Module, path: str) -> nn.Module | None:
    module = layer
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


class LoopDelta(nn.Module):
    """Per-repeat low-rank delta ``B[r] @ A[r]`` of one projection."""

    def __init__(self, repeats: int, in_features: int, out_features: int, rank: int, dtype=None, device=None):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(repeats, rank, in_features, dtype=dtype, device=device))
        self.B = nn.Parameter(torch.zeros(repeats, out_features, rank, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor, repeat: int) -> torch.Tensor:
        return F.linear(F.linear(x, self.A[repeat].to(x.dtype)), self.B[repeat].to(x.dtype))


def _add_delta_hook(layer: nn.Module, key: str):
    def hook(module, args, output):
        delta = layer.loop_delta[key]
        return output + delta(args[0], layer._loop_repeat)

    return hook


def attach_loop_deltas(layer: nn.Module, loop_config: dict) -> None:
    layer._loop_repeat = 0
    rank = int(loop_config.get("depth_lora_rank", 0) or 0)
    if rank <= 0:
        return
    repeats = num_repeats(loop_config)
    deltas = nn.ModuleDict()
    for key in loop_config["depth_lora_targets"]:
        target = _module_at(layer, LOOP_DELTA_TARGETS[key])
        if target is None:  # e.g. self_attn targets on a GDN layer
            continue
        weight = target.weight
        deltas[key] = LoopDelta(
            repeats, target.in_features, target.out_features, rank, dtype=weight.dtype, device=weight.device
        )
        target.register_forward_hook(_add_delta_hook(layer, key))
    layer.loop_delta = deltas


def _set_depth(layer: nn.Module, depth: int, repeat: int) -> None:
    layer._loop_repeat = repeat
    for name in ("linear_attn", "self_attn"):
        attention = getattr(layer, name, None)
        if attention is not None:
            attention.layer_idx = depth


def bind_depth_forward(layer: nn.Module) -> None:
    """Let ``layer.forward`` take the effective depth as keyword arguments.

    The depth (cache slot) and repeat (per-depth delta) must be set inside ``forward``, not
    before the call: gradient checkpointing re-runs ``forward`` during backward with the same
    arguments, after later depths have run the same physical layer.
    """
    # A bound method (not a closure) so that copy.deepcopy rebinds it to the copy.
    layer.forward = types.MethodType(_depth_forward, layer)


def _depth_forward(self, *args, loop_depth=None, loop_repeat=None, **kwargs):
    if loop_depth is not None:
        _set_depth(self, loop_depth, loop_repeat)
    return type(self).forward(self, *args, **kwargs)


class DepthLayer:
    """Effective-depth view of a physical decoder layer (not an ``nn.Module``)."""

    def __init__(self, layer: nn.Module, depth: int, repeat: int):
        self.layer = layer
        self.depth = depth
        self.repeat = repeat

    def __call__(self, *args, **kwargs):
        # Also set here so hooks and code outside forward see this depth.
        _set_depth(self.layer, self.depth, self.repeat)
        return self.layer(*args, loop_depth=self.depth, loop_repeat=self.repeat, **kwargs)

    def __getattr__(self, name):
        return getattr(self.layer, name)


def install_loop(text_model: nn.Module, loop_config: dict) -> None:
    """Move ``text_model.layers`` (physical) to ``loop_layers`` and expose depth views."""
    physical = text_model.layers
    if len(physical) != num_physical_layers(loop_config):
        raise ValueError(f"built {len(physical)} physical layers, loop_config needs {num_physical_layers(loop_config)}")
    for layer in physical:
        attach_loop_deltas(layer, loop_config)
        bind_depth_forward(layer)
    del text_model.layers
    text_model.loop_layers = physical
    # A plain list: the views own no parameters, so state_dict/FSDP only see loop_layers.
    text_model.layers = [DepthLayer(physical[p], depth, r) for depth, (p, r) in enumerate(depth_plan(loop_config))]


def physical_config(config):
    """Copy of ``config`` that builds only the physical layers."""
    loop_config = get_loop_config(config)
    plan = depth_plan(loop_config)
    first_depth = {}
    for depth, (physical, _) in enumerate(plan):
        first_depth.setdefault(physical, depth)
    built = copy.copy(config)
    built.layer_types = [config.layer_types[first_depth[p]] for p in range(num_physical_layers(loop_config))]
    for depth, (physical, _) in enumerate(plan):
        if config.layer_types[depth] != built.layer_types[physical]:
            raise ValueError(f"depth {depth} reuses physical layer {physical} with a different layer type")
    built.num_hidden_layers = len(built.layer_types)
    return built


# ---------------------------------------------------------------------------
# State-dict conversion
# ---------------------------------------------------------------------------


def materialize_loop_state(
    items: Iterable[tuple[str, torch.Tensor]], loop_config: dict, to_tensor=None, delta_device=None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Expand ``model.loop_layers.<p>.*`` into per-depth ``model.layers.<d>.*``.

    Non-loop tensors pass through unchanged and in order. Loop tensors are buffered
    (by reference) until the end; ``to_tensor`` materializes one buffered value (e.g.
    ``DTensor.full_tensor``) right before it is used. Per-depth deltas are merged in
    fp32 (on ``delta_device`` if given): ``W_d = W + B[r] @ A[r]``, cast back to
    ``W``'s dtype and device.
    """
    to_tensor = to_tensor or (lambda value: value)
    buffered: dict[int, dict[str, object]] = defaultdict(dict)
    head = ""
    for name, value in items:
        match = _LOOP_KEY.match(name)
        if match is None:
            yield name, value
            continue
        head = match["head"]
        buffered[int(match["p"])][match["rest"]] = value
    if not buffered:
        return
    plan = depth_plan(loop_config)
    if sorted(buffered) != list(range(num_physical_layers(loop_config))):
        raise ValueError(f"loop state has physical layers {sorted(buffered)}")
    weight_key = {path + ".weight": key for key, path in LOOP_DELTA_TARGETS.items()}
    for depth, (physical, repeat) in enumerate(plan):
        tensors = buffered[physical]
        for rest, value in tensors.items():
            if rest.startswith("loop_delta."):
                continue
            tensor = to_tensor(value)
            key = weight_key.get(rest)
            if key is not None and f"loop_delta.{key}.A" in tensors:
                device = delta_device or tensor.device
                a = to_tensor(tensors[f"loop_delta.{key}.A"])[repeat].to(device, torch.float32)
                b = to_tensor(tensors[f"loop_delta.{key}.B"])[repeat].to(device, torch.float32)
                merged = tensor.to(device, torch.float32) + b @ a
                tensor = merged.to(device=tensor.device, dtype=tensor.dtype)
            yield f"{head}model.layers.{depth}.{rest}", tensor


def compact_loop_state(
    full: dict[str, torch.Tensor],
    loop_config: dict,
    init: str,
    svd_device: str | torch.device = "cpu",
    report: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Build a loop state dict from a full (unshared) one.

    ``init`` picks the shared weight of a physical layer from the depths that use it:
    ``avg`` (fp32 mean), ``first`` or ``second`` (the last depth that uses it). With ``depth_lora_rank > 0`` each
    depth's delta ``W_depth - W_shared`` of every targeted projection is initialized by
    truncated SVD (``B = U sqrt(S)``, ``A = sqrt(S) Vh``); an all-zero delta gets the
    usual LoRA init (``A`` random, ``B`` zero) so that it can still train.
    """
    if init not in ("avg", "first", "second"):
        raise ValueError(init)
    plan = depth_plan(loop_config)
    depths_of: dict[int, list[int]] = defaultdict(list)
    for depth, (physical, _) in enumerate(plan):
        depths_of[physical].append(depth)
    out: dict[str, torch.Tensor] = {}
    pattern = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
    suffixes: dict[int, set[str]] = defaultdict(set)
    for name, tensor in full.items():
        match = pattern.match(name)
        if match is None:
            out[name] = tensor
        else:
            suffixes[int(match[1])].add(match[2])
    rank = int(loop_config.get("depth_lora_rank", 0) or 0)
    generator = torch.Generator().manual_seed(0)
    for physical in range(num_physical_layers(loop_config)):
        depths = depths_of[physical]
        names = suffixes[depths[0]]
        if any(suffixes[d] != names for d in depths):
            raise ValueError(f"depths {depths} of physical layer {physical} have different tensors")
        for rest in sorted(names):
            sources = [full[f"model.layers.{d}.{rest}"] for d in depths]
            if init == "avg":
                shared = (sum(s.float() for s in sources) / len(sources)).to(sources[0].dtype)
            elif init == "first":
                shared = sources[0].clone()
            else:
                shared = sources[-1].clone()
            out[f"{LOOP_PREFIX}{physical}.{rest}"] = shared
        if rank <= 0:
            continue
        for key in loop_config["depth_lora_targets"]:
            rest = LOOP_DELTA_TARGETS[key] + ".weight"
            if rest not in names:
                continue
            shared = out[f"{LOOP_PREFIX}{physical}.{rest}"]
            a_all, b_all = [], []
            for repeat, depth in enumerate(depths):
                delta = full[f"model.layers.{depth}.{rest}"].to(svd_device).float() - shared.to(svd_device).float()
                total = float(delta.square().sum())
                if total == 0.0:
                    a = torch.empty(rank, delta.shape[1]).uniform_(-1, 1, generator=generator) / math.sqrt(
                        delta.shape[1]
                    )
                    b = torch.zeros(delta.shape[0], rank)
                    kept = 1.0
                else:
                    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
                    k = min(rank, s.numel())
                    root = s[:k].sqrt()
                    b = torch.zeros(delta.shape[0], rank, device=delta.device)
                    a = torch.zeros(rank, delta.shape[1], device=delta.device)
                    b[:, :k] = u[:, :k] * root
                    a[:k] = root[:, None] * vh[:k]
                    kept = float(s[:k].square().sum()) / total
                a_all.append(a.cpu().to(shared.dtype))
                b_all.append(b.cpu().to(shared.dtype))
                if report is not None:
                    report.setdefault(f"{physical}.{key}", []).append(
                        {"depth": depth, "delta_fro": math.sqrt(total), "energy_kept": kept}
                    )
            out[f"{LOOP_PREFIX}{physical}.loop_delta.{key}.A"] = torch.stack(a_all)
            out[f"{LOOP_PREFIX}{physical}.loop_delta.{key}.B"] = torch.stack(b_all)
    return out
