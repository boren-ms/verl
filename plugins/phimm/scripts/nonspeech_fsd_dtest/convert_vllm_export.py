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
"""Convert a MoE phi-fastllm-2611 ``vllm_export`` (Qwen3.5-9B + flash audio encoder) to a verl ``qwen_hf`` dir.

Input (MoE vllm_export, e.g. ``.../s2-data-v3.9.3.1/42000/vllm_export/``):
  model-000{01..10}-of-00010.safetensors   LM, 427 tensors, keys already HF-style (model.layers.*, lm_head.weight, ...)
  model.safetensors.index.json            used to check every LM key comes from the shard the index names
  audio/audio_encoder.safetensors         354 tensors: ``encoder.*`` and ``audio_projection.*``
  (no ``mtp.*`` tensors; config.json/phyagi_config.json are not needed)

Output (same layout as ``.../s3-flashenc-mtp-v1-1/15/qwen_hf/`` and our V4A qwen_hf):
  model.safetensors   781 tensors, one file, metadata {"format": "pt"}
  preparation_report.json, SHA256SUMS

Key mapping:
  LM tensors        unchanged                 model.layers.5.mlp.up_proj.weight -> same
  audio tensors     + "model.embed_tokens_extend."   encoder.layers.0.qkv_proj.weight
                                              -> model.embed_tokens_extend.encoder.layers.0.qkv_proj.weight
Tensor values are copied bit-for-bit (no dtype cast, no transpose, no norm offset). ``convert`` refuses to write when
the key set, a dtype or a shape differs from the template's model.safetensors, or when the output already exists.

Non-weight files (config.json, preprocessor_config.json, tokenizer*, vocab.json, merges.txt and the remote-code
*.py files) are copied from ``--template``, a verl qwen_hf of the same architecture. The 2026-12-15 conversion used
our V4A qwen_hf ``az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4a/global_step_2289/qwen_hf/``
(its config.json is byte-identical to the s3/15 qwen_hf one). The template's SHA256SUMS/preparation_report.json
are regenerated, not copied.

Usage (on a node with the files local):
  python convert_vllm_export.py convert --src <vllm_export dir> --template <qwen_hf dir> --out <new dir> \
      [--source-uri <uri recorded in the report>] [--template-uri <uri>]
  python convert_vllm_export.py verify  --src <vllm_export dir> --out <qwen_hf dir> [--show model.layers.5. ...]
      # every tensor of the output vs the source, bitwise
  python convert_vllm_export.py reldiff --a <qwen_hf dir> --b <qwen_hf dir> [--show ...]
      # per-tensor relative L2 difference between two qwen_hf dirs (e.g. converted MoE RL/2289 vs our V4A)
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

AUDIO_PREFIX = "model.embed_tokens_extend."
WEIGHT_FILE = "model.safetensors"
SKIP_TEMPLATE = {WEIGHT_FILE, "SHA256SUMS", "preparation_report.json"}


def src_tensor_files(src):
    lm = sorted(glob.glob(os.path.join(src, "model-*-of-*.safetensors")))
    audio = os.path.join(src, "audio", "audio_encoder.safetensors")
    if not lm or not os.path.exists(audio):
        sys.exit(f"bad vllm_export dir {src}")
    return [(f, "") for f in lm] + [(audio, AUDIO_PREFIX)]


def iter_src(src):
    for f, prefix in src_tensor_files(src):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                yield prefix + k, f, k, h


def convert(args):
    if os.path.exists(os.path.join(args.out, WEIGHT_FILE)):
        sys.exit(f"{args.out}/{WEIGHT_FILE} exists; refuse to overwrite")
    with safe_open(os.path.join(args.template, WEIGHT_FILE), "pt") as t:
        tmpl = {k: (t.get_slice(k).get_dtype(), t.get_slice(k).get_shape()) for k in t.keys()}
    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    tensors = {}
    for new, f, old, h in iter_src(args.src):
        if new in tensors:
            sys.exit(f"duplicate key {new}")
        if not new.startswith(AUDIO_PREFIX) and os.path.basename(f) != index.get(old):
            sys.exit(f"index mismatch for {old}")
        tensors[new] = h.get_tensor(old)
    missing, unexpected = sorted(set(tmpl) - set(tensors)), sorted(set(tensors) - set(tmpl))
    shape_err = {
        k: [str(v.dtype), list(v.shape), tmpl[k]]
        for k, v in tensors.items()
        if k in tmpl and (list(v.shape) != list(tmpl[k][1]) or str(v.dtype).split(".")[-1] != _dt(tmpl[k][0]))
    }
    if missing or unexpected or shape_err:
        sys.exit(f"key/shape mismatch: missing={missing[:5]} unexpected={unexpected[:5]} shape={list(shape_err)[:5]}")
    os.makedirs(args.out, exist_ok=True)
    for f in sorted(os.listdir(args.template)):
        if f not in SKIP_TEMPLATE and os.path.isfile(os.path.join(args.template, f)):
            shutil.copy2(os.path.join(args.template, f), os.path.join(args.out, f))
    save_file(tensors, os.path.join(args.out, WEIGHT_FILE), metadata={"format": "pt"})
    report = {
        "source": args.source_uri or args.src,
        "template": args.template_uri or args.template,
        "converter": "plugins/phimm/scripts/nonspeech_fsd_dtest/convert_vllm_export.py (key rename only, bitwise copy)",
        "tensor_count": len(tensors),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_errors": shape_err,
        "mtp": "vllm_export carries no mtp.* tensors; HF implementation uses the primary decoder and audio encoder.",
    }
    json.dump(report, open(os.path.join(args.out, "preparation_report.json"), "w"), indent=2)
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as out:
        for f in sorted(os.listdir(args.out)):
            if f != "SHA256SUMS":
                out.write(f"{sha256(os.path.join(args.out, f))}  {f}\n")
    print(json.dumps(report))


def _dt(d):
    return {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}.get(d, d.lower())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def verify(args):
    n = bad = 0
    with safe_open(os.path.join(args.out, WEIGHT_FILE), "pt") as o:
        keys = set(o.keys())
        seen = set()
        for new, _, old, h in iter_src(args.src):
            a, b = h.get_tensor(old), o.get_tensor(new)
            ok = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))
            n += 1
            bad += not ok
            seen.add(new)
            if not ok or any(s in new for s in args.show):
                print(f"{'OK ' if ok else 'BAD'} {new} <- {old} {tuple(a.shape)} {a.dtype}")
    print(f"bitwise equal: {n - bad}/{n}; keys only in converted: {sorted(keys - seen)}")


def reldiff(args):
    rows = []
    with (
        safe_open(os.path.join(args.a, WEIGHT_FILE), "pt") as a,
        safe_open(os.path.join(args.b, WEIGHT_FILE), "pt") as b,
    ):
        for k in sorted(set(a.keys()) | set(b.keys())):
            if k not in a.keys() or k not in b.keys():
                rows.append((k, float("nan")))
                continue
            x, y = a.get_tensor(k).float(), b.get_tensor(k).float()
            rows.append((k, ((x - y).norm() / y.norm().clamp_min(1e-12)).item()))
    groups = {}
    for k, r in rows:
        g = "audio" if k.startswith(AUDIO_PREFIX) else "lm"
        groups.setdefault(g, []).append(r)
    for g, v in groups.items():
        v = sorted(v)
        print(f"{g}: n={len(v)} min={v[0]:.3e} median={v[len(v) // 2]:.3e} max={v[-1]:.3e}")
    for k, r in sorted(rows, key=lambda x: -x[1] if x[1] == x[1] else -1e9)[: args.top]:
        print(f"  top {r:.3e} {k}")
    for k, r in rows:
        if any(s in k for s in args.show):
            print(f"  {r:.3e} {k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--src", required=True)
    c.add_argument("--template", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--source-uri")
    c.add_argument("--template-uri")
    v = sub.add_parser("verify")
    v.add_argument("--src", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--show", nargs="*", default=[])
    r = sub.add_parser("reldiff")
    r.add_argument("--a", required=True)
    r.add_argument("--b", required=True)
    r.add_argument("--top", type=int, default=8)
    r.add_argument("--show", nargs="*", default=[])
    args = ap.parse_args()
    {"convert": convert, "verify": verify, "reldiff": reldiff}[args.cmd](args)


if __name__ == "__main__":
    main()
