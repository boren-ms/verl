# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Convert a MoE/PhyAGI Qwen3.5-audio checkpoint to a verl ``qwen_hf`` directory.

Main input: a LoRA-merged PhyAGI state dict ``.pt``
  * ``<step>_merged/mp_rank_00_model_states.pt`` ({"module": {...}}, LoRA already folded in), or
  * MoE ``eval.py --merge_lora_only`` output ``<step>/lora_merged_model_states.pt`` (bare dict, PEFT
    ``.base_layer.`` segments left in the key names).
  A raw training ``<step>/mp_rank_00_model_states.pt`` that still has ``lora_A``/``lora_B`` tensors is also
  accepted: the adapters are folded in as ``W + scale * (B @ A)`` computed in FP64 and rounded once to the base
  dtype (bf16), with ``scale = lora.lora_alpha / lora.r`` from the checkpoint ``config.json`` unless
  ``--lora-scale``. FP64 reproduces the existing ``40_merged/mp_rank_00_model_states.pt`` bit for bit; MoE's
  ``lora_merged_model_states.pt`` is an FP32-level merge that differs by at most 1 bf16 ulp on ~0.005% of the
  merged elements.

Second input: a MoE ``vllm_export`` dir (``model-*-of-*.safetensors`` + ``audio/audio_encoder.safetensors``),
the path of ``plugins/phimm/scripts/nonspeech_fsd_dtest/convert_vllm_export.py`` on boren/main_2611_dev.
``vllm_export`` has no ``mtp.*`` tensors, so its output has none either.

Key mapping (PhyAGI .pt -> qwen_hf):
  ``.base_layer.`` removed                 model.layers.3.self_attn.q_proj.base_layer.weight -> ...q_proj.weight
  everything else unchanged                model.layers.*, model.norm.*, model.embed_tokens.*, lm_head.*,
                                           model.embed_tokens_extend.* (audio encoder + projection), mtp.*
  (vllm_export: audio keys get the ``model.embed_tokens_extend.`` prefix back; LM keys unchanged.)
``mtp.*`` is kept by default (``--drop-mtp`` removes it). The HF class ignores ``mtp.*`` on load and the verl vLLM
plugin skips it; it is kept so the qwen_hf stays a complete copy of the checkpoint. Tensor values are copied
bit-for-bit (no dtype cast) except for LoRA folding.

Non-weight files come from ``--template`` (a qwen_hf of the same architecture, e.g. the producer baseline
qwen_hf). ``config.json`` is by default rebuilt from the checkpoint's own ``config.json``: ``model_type`` set to
``qwen3_5_audio`` and ``architectures``/``auto_map`` appended from the template (``--config template`` copies the
template's file instead).

Usage:
  python convert_to_qwen_hf.py convert --src <ckpt dir | .pt | vllm_export dir> --template <qwen_hf dir> \
      --out <new dir> [--tag T] [--step N] [--source-uri URI] [--template-uri URI] [--check-load] [--upload az://...]
  python convert_to_qwen_hf.py verify  --src <same src> --out <qwen_hf dir>     # output vs source, bitwise
  python convert_to_qwen_hf.py compare --a <qwen_hf dir> --b <qwen_hf dir>      # two qwen_hf dirs, per tensor
  python convert_to_qwen_hf.py check-load --out <qwen_hf dir>                    # AutoModelForCausalLM load check
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

AUDIO_PREFIX = "model.embed_tokens_extend."
MTP_PREFIX = "mtp."
KNOWN_PREFIXES = ("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head.", AUDIO_PREFIX, MTP_PREFIX)
WEIGHT_FILE = "model.safetensors"
PT_CANDIDATES = ("lora_merged_model_states.pt", "mp_rank_00_model_states.pt")
# Files in the template that are outputs of a conversion, not assets.
SKIP_TEMPLATE = {
    WEIGHT_FILE,
    "model.safetensors.index.json",
    "SHA256SUMS",
    "preparation_report.json",
    "export_provenance.json",
    "final_pipeline_provenance.json",
    "checkpoint_pipeline_provenance.json",
}
LORA_RE = re.compile(r"^(?P<prefix>.+)\.lora_(?P<ab>[AB])\.(?P<adapter>[^.]+)\.weight$")
CONVERTER = "plugins/qwen35_audio/scripts/convert_to_qwen_hf.py"


# ----------------------------------------------------------------------------- source loading


def resolve_src(src):
    """Return (kind, path) where kind is "pt" or "vllm_export"."""
    if os.path.isfile(src):
        return "pt", src
    if glob.glob(os.path.join(src, "model-*-of-*.safetensors")):
        return "vllm_export", src
    for name in PT_CANDIDATES:
        if os.path.isfile(os.path.join(src, name)):
            return "pt", os.path.join(src, name)
    sys.exit(f"{src}: no {' / '.join(PT_CANDIDATES)} and not a vllm_export dir")


def load_pt(path):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if isinstance(state, dict) and "module" in state and isinstance(state["module"], dict):
        state = state["module"]
    if not isinstance(state, dict):
        sys.exit(f"{path}: expected a state dict, got {type(state).__name__}")
    return state


def lora_scale_from_config(config_path):
    lora = json.load(open(config_path)).get("lora") or {}
    if "lora_alpha" not in lora or "r" not in lora:
        sys.exit(f"{config_path}: no lora.lora_alpha / lora.r; pass --lora-scale")
    return lora["lora_alpha"] / lora["r"]


def merge_lora(state, scale, dtype=torch.float64):
    """Fold every lora_A/lora_B pair into its base weight; return (state, merged module names)."""
    pairs = {}
    for k in state:
        m = LORA_RE.match(k)
        if m:
            pairs.setdefault(m.group("prefix"), {})[m.group("ab")] = k
    merged = []
    for prefix, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            sys.exit(f"incomplete LoRA pair at {prefix}: {ab}")
        base_key = next((c for c in (f"{prefix}.base_layer.weight", f"{prefix}.weight") if c in state), None)
        if base_key is None:
            sys.exit(f"no base weight for LoRA module {prefix}")
        base, a, b = state[base_key], state.pop(ab["A"]), state.pop(ab["B"])
        state[base_key] = (base.to(dtype) + scale * (b.to(dtype) @ a.to(dtype))).to(base.dtype)
        merged.append(prefix)
    leftover = [k for k in state if ".lora_" in k]
    if leftover:
        sys.exit(f"unmerged LoRA tensors left: {leftover[:5]}")
    return state, merged


def map_pt_keys(state, drop_mtp):
    out = {}
    unknown = []
    for k, v in state.items():
        new = k.replace(".base_layer.", ".")
        if not new.startswith(KNOWN_PREFIXES):
            unknown.append(k)
            continue
        if drop_mtp and new.startswith(MTP_PREFIX):
            continue
        if new in out:
            sys.exit(f"duplicate key after .base_layer. removal: {k} -> {new}")
        out[new] = v
    if unknown:
        sys.exit(f"keys outside {KNOWN_PREFIXES}: {unknown[:10]}")
    return out


def load_vllm_export(src):
    lm = sorted(glob.glob(os.path.join(src, "model-*-of-*.safetensors")))
    audio = os.path.join(src, "audio", "audio_encoder.safetensors")
    if not lm or not os.path.exists(audio):
        sys.exit(f"bad vllm_export dir {src}")
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for f, prefix in [(f, "") for f in lm] + [(audio, AUDIO_PREFIX)]:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if not prefix and os.path.basename(f) != index.get(k):
                    sys.exit(f"index mismatch for {k}")
                if prefix + k in out:
                    sys.exit(f"duplicate key {prefix + k}")
                out[prefix + k] = h.get_tensor(k)
    return out


def load_source(args):
    """Return (tensors, info) with tensors already in qwen_hf key space."""
    kind, path = resolve_src(args.src)
    info = {"kind": kind, "path": path}
    if kind == "vllm_export":
        tensors = load_vllm_export(path)
        info["config"] = os.path.join(path, "phyagi_config.json")
        return tensors, info
    state = load_pt(path)
    info["source_tensors"] = len(state)
    info["config"] = os.path.join(os.path.dirname(path), "config.json")
    if any(LORA_RE.match(k) for k in state):
        scale = args.lora_scale if args.lora_scale is not None else lora_scale_from_config(info["config"])
        state, merged = merge_lora(dict(state), scale, getattr(torch, args.merge_dtype))
        info["lora_merge"] = {
            "scale": scale,
            "merged_modules": len(merged),
            "arithmetic": args.merge_dtype,
            "output_dtype": "base weight dtype",
        }
    else:
        info["lora_merge"] = None
    return map_pt_keys(state, args.drop_mtp), info


# ----------------------------------------------------------------------------- helpers


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _dt(d):
    return {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}.get(d, d.lower())


def header(path):
    with safe_open(path, "pt") as h:
        return {k: (_dt(h.get_slice(k).get_dtype()), list(h.get_slice(k).get_shape())) for k in h.keys()}


def build_config(src_config, template, mode):
    tmpl = json.load(open(os.path.join(template, "config.json")))
    if mode == "template" or not os.path.isfile(src_config):
        return json.dumps(tmpl, indent=2), "template"
    cfg = json.load(open(src_config))
    cfg["model_type"] = tmpl["model_type"]
    for k in ("architectures", "auto_map"):
        cfg.pop(k, None)
        if k in tmpl:
            cfg[k] = tmpl[k]
    return json.dumps(cfg, indent=2), "checkpoint"


# ----------------------------------------------------------------------------- commands


def convert(args):
    if os.path.exists(os.path.join(args.out, WEIGHT_FILE)):
        sys.exit(f"{args.out}/{WEIGHT_FILE} exists; refuse to overwrite")
    tensors, info = load_source(args)
    tmpl = header(os.path.join(args.template, WEIGHT_FILE))
    core = lambda keys: {k for k in keys if not k.startswith(MTP_PREFIX)}  # noqa: E731
    missing, unexpected = sorted(core(tmpl) - core(tensors)), sorted(core(tensors) - core(tmpl))
    shape_err = {
        k: [str(v.dtype).split(".")[-1], list(v.shape), tmpl[k]]
        for k, v in tensors.items()
        if k in tmpl and [str(v.dtype).split(".")[-1], list(v.shape)] != list(tmpl[k])
    }
    if missing or unexpected or shape_err:
        sys.exit(
            f"key/shape mismatch vs template: missing={missing[:5]} unexpected={unexpected[:5]} "
            f"shape={list(shape_err.items())[:5]}"
        )
    os.makedirs(args.out, exist_ok=True)
    config_text, config_from = build_config(info["config"], args.template, args.config)
    assets = {}
    for f in sorted(os.listdir(args.template)):
        if f in SKIP_TEMPLATE or f == "config.json" or not os.path.isfile(os.path.join(args.template, f)):
            continue
        shutil.copy2(os.path.join(args.template, f), os.path.join(args.out, f))
        assets[f] = sha256(os.path.join(args.out, f))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        f.write(config_text)
    metadata = {"format": "pt"} if args.metadata_format else None
    print(f"saving {len(tensors)} tensors -> {args.out}/{WEIGHT_FILE}", flush=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(args.out, WEIGHT_FILE), metadata=metadata)
    mtp_keys = [k for k in tensors if k.startswith(MTP_PREFIX)]
    prov = {
        "tag": args.tag,
        "step": args.step,
        "checkpoint": args.source_uri or info["path"],
        "source_kind": info["kind"],
        "source_size": os.path.getsize(info["path"]) if info["kind"] == "pt" else None,
        "source_tensors": info.get("source_tensors"),
        "lora_merge": info.get("lora_merge"),
        "producer_baseline": args.template_uri or args.template,
        "config_from": config_from,
        "assets_sha256": assets,
        "tensor_count": len(tensors),
        "preserved_mtp_keys": mtp_keys,
        "model_safetensors_sha256": sha256(os.path.join(args.out, WEIGHT_FILE)),
        "converter": CONVERTER,
        "target": args.upload or args.out,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    del tensors
    with open(os.path.join(args.out, "export_provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    if args.check_load:
        check_load(args)
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as out:
        for f in sorted(os.listdir(args.out)):
            if f != "SHA256SUMS" and os.path.isfile(os.path.join(args.out, f)):
                digest = prov["model_safetensors_sha256"] if f == WEIGHT_FILE else sha256(os.path.join(args.out, f))
                out.write(f"{digest}  {f}\n")
    if args.upload:
        upload(args.out, args.upload)
    print(json.dumps({k: v for k, v in prov.items() if k not in ("assets_sha256", "preserved_mtp_keys")}, indent=2))


def upload(local, remote):
    import blobfile as bf

    remote = remote.rstrip("/")
    for f in sorted(os.listdir(local)):
        if os.path.isfile(os.path.join(local, f)) and bf.exists(f"{remote}/{f}"):
            sys.exit(f"{remote}/{f} exists; refuse to overwrite")
    for f in sorted(os.listdir(local)):
        if os.path.isfile(os.path.join(local, f)):
            bf.copy(os.path.join(local, f), f"{remote}/{f}", overwrite=False)
            assert bf.stat(f"{remote}/{f}").size == os.path.getsize(os.path.join(local, f)), f
    print(f"uploaded -> {remote}/")


def check_load(args):
    """Load with the registered hf_qwen35_audio classes; fail on missing/unexpected/mismatched keys."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    import hf_qwen35_audio  # noqa: F401 -- registers qwen3_5_audio with the Auto* classes
    from transformers import AutoModelForCausalLM

    model, loading = AutoModelForCausalLM.from_pretrained(
        args.out,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    bad = {k: v for k, v in loading.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    n = sum(p.numel() for p in model.parameters())
    counts = {k: len(v) for k, v in loading.items()}
    print(f"check-load: {type(model).__name__} {n / 1e9:.3f}B params; loading_info={counts}")
    if bad:
        sys.exit(f"check-load failed: { {k: list(v)[:5] for k, v in bad.items()} }")
    with safe_open(os.path.join(args.out, WEIGHT_FILE), "pt") as h:
        sd = model.state_dict()
        diff = [k for k in h.keys() if k in sd and not torch.equal(sd[k], h.get_tensor(k))]
    if diff:
        sys.exit(f"check-load: loaded parameters differ from the file: {diff[:5]}")
    print("check-load: OK (no missing/unexpected keys; loaded parameters equal the file)")


def _bitwise(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    )


def verify(args):
    tensors, info = load_source(args)
    n = bad = 0
    with safe_open(os.path.join(args.out, WEIGHT_FILE), "pt") as o:
        keys = set(o.keys())
        for k, a in tensors.items():
            ok = k in keys and _bitwise(a.contiguous(), o.get_tensor(k))
            n += 1
            bad += not ok
            if not ok or any(s in k for s in args.show):
                print(f"{'OK ' if ok else 'BAD'} {k} {tuple(a.shape)} {a.dtype}")
    print(
        f"source {info['kind']} {info['path']}: bitwise equal {n - bad}/{n}; "
        f"keys only in output: {sorted(keys - set(tensors))[:10]}"
    )
    sys.exit(1 if bad else 0)


def compare(args):
    pa, pb = os.path.join(args.a, WEIGHT_FILE), os.path.join(args.b, WEIGHT_FILE)
    with safe_open(pa, "pt") as a, safe_open(pb, "pt") as b:
        ka, kb = set(a.keys()), set(b.keys())
        rows = []
        for k in sorted(ka & kb):
            x, y = a.get_tensor(k), b.get_tensor(k)
            if x.dtype != y.dtype or x.shape != y.shape:
                rows.append((k, "meta", f"{x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}", None))
                continue
            if _bitwise(x, y):
                rows.append((k, "equal", 0.0, 0.0))
                continue
            d = x.float() - y.float()
            rows.append((k, "diff", d.abs().max().item(), (d.norm() / y.float().norm().clamp_min(1e-12)).item()))
    groups = {}
    for k, status, *_ in rows:
        g = "mtp" if k.startswith(MTP_PREFIX) else "audio" if k.startswith(AUDIO_PREFIX) else "lm"
        groups.setdefault(g, {}).setdefault(status, 0)
        groups[g][status] += 1
    summary = {
        "a": args.a,
        "b": args.b,
        "keys_a": len(ka),
        "keys_b": len(kb),
        "only_in_a": sorted(ka - kb),
        "only_in_b": sorted(kb - ka),
        "bitwise_equal": sum(r[1] == "equal" for r in rows),
        "different": sum(r[1] == "diff" for r in rows),
        "meta_mismatch": [r[0] for r in rows if r[1] == "meta"],
        "max_abs_diff": max([r[2] for r in rows if r[1] == "diff"], default=0.0),
        "max_rel_l2": max([r[3] for r in rows if r[1] == "diff"], default=0.0),
        "by_group": groups,
        "file_sha256_equal": None,
    }
    if args.file_sha:
        summary["file_sha256_equal"] = sha256(pa) == sha256(pb)
    for k, status, mx, rel in sorted([r for r in rows if r[1] == "diff"], key=lambda r: -r[3])[: args.top]:
        print(f"  diff max_abs={mx:.3e} rel_l2={rel:.3e} {k}")
    print(json.dumps(summary, indent=2))
    if args.json:
        json.dump({"summary": summary, "rows": rows}, open(args.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True, help="checkpoint dir, state-dict .pt, or vllm_export dir (local)")
        p.add_argument("--out", required=True)
        p.add_argument("--lora-scale", type=float, help="override lora_alpha / r from the checkpoint config.json")
        p.add_argument(
            "--merge-dtype",
            choices=("float64", "float32"),
            default="float64",
            help="arithmetic dtype for folding raw LoRA adapters (float64 matches *_merged ckpts)",
        )
        p.add_argument("--drop-mtp", action="store_true", help="do not keep mtp.* tensors")
        p.add_argument("--show", nargs="*", default=[])
    c = sub.choices["convert"]
    c.add_argument("--template", required=True, help="qwen_hf dir supplying tokenizer/processor/remote-code files")
    c.add_argument("--config", choices=("checkpoint", "template"), default="checkpoint")
    c.add_argument("--metadata-format", action="store_true", help='write safetensors metadata {"format": "pt"}')
    c.add_argument("--tag")
    c.add_argument("--step", type=int)
    c.add_argument("--source-uri", help="URI recorded as provenance checkpoint (default: local path)")
    c.add_argument("--template-uri", help="URI recorded as provenance producer_baseline (default: local path)")
    c.add_argument("--check-load", action="store_true", help="run check-load after writing")
    c.add_argument("--upload", help="az:// dir to upload the result to (refuses to overwrite)")
    r = sub.add_parser("compare")
    r.add_argument("--a", required=True)
    r.add_argument("--b", required=True)
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--file-sha", action="store_true", help="also compare the sha256 of the two model.safetensors")
    r.add_argument("--json", help="write per-tensor rows here")
    k = sub.add_parser("check-load")
    k.add_argument("--out", required=True)
    args = ap.parse_args()
    {"convert": convert, "verify": verify, "compare": compare, "check-load": check_load}[args.cmd](args)


if __name__ == "__main__":
    main()
