"""MOSS LoRA parity: vLLM adapter path vs vLLM merged path vs the training-side FSDP forward.

One seeded random LoRA (r/alpha/target regex of the R4 G1 recipe, B != 0) on the seed model is
evaluated on N training windows by teacher forcing the seed model's greedy output:

  (i)   vLLM, LoRA as adapter (merge=false; verl's TensorLoRARequest loading path)
  (ii)  vLLM, LoRA merged into the bf16 base (merge=true; same peft ``merge()`` as verl's sync)
  (iii) HF + PEFT under FSDP2 on one rank, bf16 params, Qwen3DecoderLayer units, flash-attn 2
        (actor ``model_dtype=bf16``), logprobs with verl's ``logprobs_from_logits``

and by greedy decoding with each path. Stages (separate processes, one GPU):

  python lora_parity.py base    OUT   # vLLM seed greedy -> teacher sequences
  python lora_parity.py lora    OUT   # random LoRA; saves adapter + merged model; (iii) TF + greedy
  python lora_parity.py vllm    OUT --path adapter|merged
  python lora_parity.py compare OUT

Env: MOSS_RL_MODEL (seed HF dir), MOSS_RL_DATA (600 s window jsonl), VLLM_PLUGINS=moss_td.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

TARGET = r"model.language_model.layers.\d+.(self_attn.(q_proj|k_proj|v_proj|o_proj)|mlp.(gate_proj|up_proj|down_proj))"
SR = 16000


def windows(args):
    from recipe.phimm.utils.audio import load_audio

    rows = [json.loads(x) for x in open(os.environ["MOSS_RL_DATA"]) if x.strip()]
    pick = sorted(random.Random(args.seed).sample(range(len(rows)), args.n))
    out = []
    for i in pick:
        r = rows[i]
        audio, rate = load_audio({"audio_path": r["audio_path"]})
        assert rate == SR, rate
        out.append((r["id"], np.asarray(audio, dtype=np.float32)))
    return out


def processor():
    from vibevoice_asr.moss.rl_agent import moss_processor

    return moss_processor(os.environ["MOSS_RL_MODEL"])


def eos_id():
    return processor()[0].tokenizer.eos_token_id


# ----------------------------------------------------------------------------- vLLM


def llm(model, enable_lora, rank):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # apply_model with a local function
    from vllm import LLM

    kw = dict(
        model=model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=32768,
        max_num_batched_tokens=32768,
        max_num_seqs=64,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=float(os.environ.get("PARITY_GPU_UTIL", "0.5")),
        limit_mm_per_prompt={"audio": 1},
        seed=0,
        logprobs_mode="raw_logprobs",
    )
    if enable_lora:
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        kw.update(enable_lora=True, max_loras=1, max_lora_rank=get_vllm_max_lora_rank(rank))
    return LLM(**kw)


def active_lora_modules(model):
    """HF-style names (layers.N.self_attn.q_proj ...) whose vLLM LoRA slot holds a non-zero A and B.

    Expands packed layers per output slice (qkv_proj -> q/k/v, gate_up_proj -> gate/up), so an
    adapter module that vLLM silently drops (not wrapped, or a packed slice left empty) is missing.
    Also returns wrapped LoRA modules outside the decoder (must be none).
    """
    mgr = model.lora_manager
    packed = mgr.packed_modules_mapping
    active, outside = [], []
    for name, mod in mgr.modules.items():
        if not name.startswith("language_model."):
            outside.append(name)
        a, b = getattr(mod, "lora_a_stacked", None), getattr(mod, "lora_b_stacked", None)
        if a is None or b is None:
            continue
        leaf = name.rsplit(".", 1)[-1]
        subs = packed.get(leaf, [leaf]) if len(a) > 1 else [leaf]
        assert len(subs) == len(a) == len(b), (name, subs, len(a))
        prefix = name[name.find("layers.") :] if "layers." in name else name
        prefix = prefix.rsplit(".", 1)[0]
        for sub, sa, sb in zip(subs, a, b, strict=True):
            if bool(sa.abs().sum() > 0) and bool(sb.abs().sum() > 0):
                active.append(f"{prefix}.{sub}")
    return {"active": sorted(active), "outside_decoder": sorted(outside)}


def vllm_run(args, path):
    from vllm import SamplingParams

    out = Path(args.out)
    _, _, prompt_ids = processor()
    wins = windows(args)
    lora_request = None
    if path == "base":
        engine = llm(os.environ["MOSS_RL_MODEL"], False, 0)
    elif path == "merged":
        engine = llm(str(out / "merged_model"), False, 0)
    else:
        from safetensors.torch import load_file

        from verl.utils.vllm import TensorLoRARequest, VLLMHijack

        VLLMHijack.hijack()  # verl's tensor LoRA loader (same as the rollout's adapter sync)
        cfg = json.loads((out / "adapter" / "peft_config.json").read_text())
        engine = llm(os.environ["MOSS_RL_MODEL"], True, cfg["r"])
        lora_request = TensorLoRARequest(
            lora_name="parity",
            lora_int_id=1,
            lora_path="/parity_lora",
            peft_config=cfg,
            lora_tensors=load_file(str(out / "adapter" / "lora.safetensors")),
        )
    eos = eos_id()
    greedy = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=20480, stop_token_ids=[eos])
    reqs = [{"prompt_token_ids": list(prompt_ids), "multi_modal_data": {"audio": (a, SR)}} for _, a in wins]
    gen = engine.generate(reqs, greedy, lora_request=lora_request)
    result = {"greedy": {wid: list(o.outputs[0].token_ids) for (wid, _), o in zip(wins, gen, strict=True)}}
    if path == "adapter":  # after generate the adapter is loaded and active in slot 0
        result["lora_modules"] = engine.apply_model(active_lora_modules)[0]
    if path != "base":
        teacher = json.loads((out / "teacher.json").read_text())
        tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        reqs = [
            {"prompt_token_ids": list(prompt_ids) + teacher[wid], "multi_modal_data": {"audio": (a, SR)}}
            for wid, a in wins
        ]
        res = engine.generate(reqs, tf, lora_request=lora_request)
        lp, am = {}, {}
        for (wid, _), o in zip(wins, res, strict=True):
            resp = teacher[wid]
            pl = o.prompt_logprobs[-len(resp) :]
            ids = o.prompt_token_ids[-len(resp) :]
            assert list(ids) == resp
            lp[wid] = [d[t].logprob for d, t in zip(pl, resp, strict=True)]
            am[wid] = [next(k for k, v in d.items() if v.rank == 1) for d in pl]
        result["tf_logprob"] = lp
        result["tf_argmax_match"] = am
    if path == "base":
        (out / "teacher.json").write_text(json.dumps(result["greedy"]))
    (out / f"vllm_{path}.json").write_text(json.dumps(result))


# ----------------------------------------------------------------------------- HF / FSDP


def hf_model(attn="flash_attention_2"):
    from transformers import AutoConfig

    from verl.utils.model import get_hf_auto_model_class

    path = os.environ["MOSS_RL_MODEL"]
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = get_hf_auto_model_class(cfg)
    return cls.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation=attn, trust_remote_code=True)


@torch.no_grad()
def randomize_lora(model, std, seed):
    """Seeded B != 0 (A keeps peft's kaiming init, also seeded)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.copy_((torch.randn(p.shape, generator=g) * std).to(p.dtype))


def lora_run(args):
    import torch.distributed as dist
    from peft import LoraConfig, TaskType, get_peft_model
    from peft.tuners.lora import LoraLayer
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import save_file
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    out = Path(args.out)
    device = "cpu" if args.merge_only else "cuda"
    if device == "cuda":
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29533")
        dist.init_process_group("nccl", rank=0, world_size=1)
        torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    model = hf_model("sdpa" if args.merge_only else "flash_attention_2")  # weights-only on CPU
    rank, alpha, adapter = args.rank, args.alpha, None
    if args.adapter:  # a trained adapter (verl model_merger output) instead of the random LoRA
        from safetensors.torch import load_file

        acfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
        rank, alpha = int(acfg["r"]), int(acfg["lora_alpha"])
        adapter = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))
    cfg = dict(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha, target_modules=TARGET, bias="none")
    model = get_peft_model(model, LoraConfig(**cfg))
    for p in model.parameters():  # verl casts the adapter to the bf16 base dtype
        if p.requires_grad and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
    if adapter is None:
        randomize_lora(model, args.b_std, args.seed)
    else:
        from peft.utils.save_and_load import set_peft_model_state_dict

        res = set_peft_model_state_dict(model, adapter)
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        assert not [k for k in res.missing_keys if "lora_" in k], [k for k in res.missing_keys if "lora_" in k][:5]
    targets = sorted({n.split(".lora_")[0] for n, _ in model.named_parameters() if ".lora_" in n})
    assert targets and all(".language_model.layers." in t for t in targets), targets[:3]
    model = model.to(device)

    # adapter tensors exactly as verl collects them (get_peft_model_state_dict, base_model.model.* names)
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    lora_sd = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}
    save_file(lora_sd, str(out / "adapter" / "lora.safetensors"))
    pc = model.peft_config["default"].to_dict()
    pc = {k: (sorted(v) if isinstance(v, set) else v) for k, v in pc.items()}
    pc["task_type"] = str(pc["task_type"].value if hasattr(pc["task_type"], "value") else pc["task_type"])
    (out / "adapter" / "peft_config.json").write_text(json.dumps(pc, default=str))

    # merged path: peft merge() on the bf16 base (what merged_lora_context does), then HF names
    stats = {"layers": 0, "delta_rel_norm": [], "merge_lost_frac": [], "merge_rel_err": [], "zero_delta": []}
    base_backup = {}
    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, LoraLayer):
                w = m.get_base_layer().weight
                base_backup[name] = w.detach().clone()
                exact32 = (m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()) * m.scaling[
                    "default"
                ]
                m.merge()
                got = w.float() - base_backup[name].float()
                stats["layers"] += 1
                if not bool(exact32.abs().sum() > 0):
                    stats["zero_delta"].append(name)
                stats["delta_rel_norm"].append((exact32.norm() / base_backup[name].float().norm()).item())
                stats["merge_rel_err"].append(((got - exact32).norm() / exact32.norm()).item())
                stats["merge_lost_frac"].append(((got == 0) & (exact32 != 0)).float().mean().item())
        merged = {}
        for k, v in model.base_model.model.state_dict().items():
            if "lora_" in k:
                continue
            merged[k.replace(".base_layer", "")] = v.detach().cpu().contiguous()
        for name, m in model.named_modules():  # restore the exact base (backup_adapters=True path)
            if isinstance(m, LoraLayer):
                m.get_base_layer().weight.copy_(base_backup[name])
                m.merged_adapters = []
    if not args.merge_only:
        save_merged(merged, out / "merged_model")
    del merged, base_backup
    assert not stats["zero_delta"], stats["zero_delta"]
    stats = {
        k: (v if not isinstance(v, list) or k == "zero_delta" else {"mean": float(np.mean(v)), "max": float(np.max(v))})
        for k, v in stats.items()
    }
    stats["targets"] = sorted(t[t.index("layers.") :] for t in targets)
    stats["rank_alpha"] = [rank, alpha]
    (out / "merge_stats.json").write_text(json.dumps(stats, indent=2))
    print("merge", {k: v for k, v in stats.items() if k != "targets"}, flush=True)
    if args.merge_only or args.skip_fsdp:
        return

    # (iii) FSDP2 on one rank, Qwen3DecoderLayer units + root, bf16 params / fp32 reduce
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for m in model.modules():
        if type(m).__name__ == "Qwen3DecoderLayer":
            fully_shard(m, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model.eval()
    proc, prompt_text, _ = processor()
    teacher = json.loads((out / "teacher.json").read_text())
    eos = proc.tokenizer.eos_token_id
    res = {"tf_logprob": {}, "tf_logprob_nolora": {}, "greedy": {}, "tf_argmax_match": {}}
    for wid, audio in windows(args):
        inp = proc(text=prompt_text, audio=[audio], return_tensors="pt")
        resp = torch.tensor(teacher[wid])
        ids = torch.cat([inp["input_ids"][0], resp]).unsqueeze(0).cuda()
        p = inp["input_ids"].shape[1]
        mm = {
            "input_features": inp["input_features"].to(torch.bfloat16).cuda(),
            "audio_feature_lengths": inp["audio_feature_lengths"].cuda(),
        }
        pos = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
        att = torch.ones_like(ids)

        with torch.no_grad():
            res["tf_logprob"][wid], am = tf_logprob(model, ids, att, pos, mm, p)
            res["tf_argmax_match"][wid] = am
            with model.disable_adapter():
                res["tf_logprob_nolora"][wid], _ = tf_logprob(model, ids, att, pos, mm, p)
            g = model.generate(
                input_ids=inp["input_ids"].cuda(),
                attention_mask=torch.ones_like(inp["input_ids"]).cuda(),
                **mm,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos,
                pad_token_id=eos,
            )
        res["greedy"][wid] = g[0, p:].cpu().tolist()
        print(wid, len(teacher[wid]), len(res["greedy"][wid]), flush=True)
    (out / "hf_fsdp.json").write_text(json.dumps(res))
    dist.destroy_process_group()


def tf_logprob(model, ids, att, pos, mm, p):
    """Teacher-forced logprob of ids[p:] and the argmax at each of those positions."""
    from verl.utils.torch_functional import logprobs_from_logits

    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False, **mm).logits
    lg = logits[0, p - 1 : -1]
    return logprobs_from_logits(lg, ids[0, p:]).float().cpu().tolist(), lg.argmax(-1).cpu().tolist()


def save_merged(sd, path: Path):
    import shutil

    from safetensors.torch import save_file

    src = Path(os.environ["MOSS_RL_MODEL"])
    path.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith((".safetensors", ".bin")) and f.name != "model.safetensors.index.json":
            shutil.copy2(f, path / f.name)
    # tied lm_head is regenerated by the loader; keep names as the HF checkpoint has them
    save_file(sd, str(path / "model.safetensors"), metadata={"format": "pt"})


# ----------------------------------------------------------------------------- compare


def stats(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b))
    return {
        "mean": float(d.mean()),
        "p99": float(np.percentile(d, 99)),
        "max": float(d.max()),
        "n_tokens": int(d.size),
    }


def greedy_agree(x, y, cap):
    """Exact-match rate, mean common-prefix fraction and token-position agreement of two greedy decodes
    (both truncated to the first ``cap`` tokens; HF greedy is only run that far)."""
    exact, pref, same, total = 0, [], 0, 0
    for k in x:
        a, b = x[k][:cap], y[k][:cap]
        exact += a == b
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        pref.append(n / max(len(a), len(b), 1))
        same += sum(u == v for u, v in zip(a, b, strict=False))
        total += max(len(a), len(b))
    return {
        "exact_match": exact / len(x),
        "mean_common_prefix_frac": float(np.mean(pref)),
        "positional_token_agree": same / max(total, 1),
    }


def compare(args):
    out = Path(args.out)
    teacher = json.loads((out / "teacher.json").read_text())
    paths = {
        "i_adapter": json.loads((out / "vllm_adapter.json").read_text()),
        "ii_merged": json.loads((out / "vllm_merged.json").read_text()),
    }
    if (out / "hf_fsdp.json").exists():
        paths["iii_fsdp"] = json.loads((out / "hf_fsdp.json").read_text())
    pairs = [
        p
        for p in (("i_adapter", "iii_fsdp"), ("ii_merged", "iii_fsdp"), ("i_adapter", "ii_merged"))
        if set(p) <= set(paths)
    ]
    keys = sorted(teacher)

    def flat(p, field="tf_logprob"):
        return [v for k in keys for v in paths[p][field][k]] if p in paths else None

    rep = {
        "greedy_cap_tokens": args.max_new_tokens,
        "windows": len(keys),
        "teacher_tokens": sum(len(teacher[k]) for k in keys),
        "tf_logprob_absdiff": {},
    }
    for a, b in pairs:
        rep["tf_logprob_absdiff"][f"{a}~{b}"] = stats(flat(a), flat(b))
    if "iii_fsdp" in paths:
        rep["lora_effect_iii_vs_nolora"] = stats(flat("iii_fsdp"), flat("iii_fsdp", "tf_logprob_nolora"))
    rep["greedy_agree"] = {
        f"{a}~{b}": greedy_agree(paths[a]["greedy"], paths[b]["greedy"], args.max_new_tokens) for a, b in pairs
    }
    rep["tf_top1_agree"] = {
        f"{a}~{b}": float(np.mean(np.asarray(flat(a, "tf_argmax_match")) == np.asarray(flat(b, "tf_argmax_match"))))
        for a, b in pairs
    }
    if "iii_fsdp" in paths:
        rep["greedy_agree"]["seed~iii_fsdp"] = greedy_agree(teacher, paths["iii_fsdp"]["greedy"], args.max_new_tokens)
    rep["merge_stats"] = json.loads((out / "merge_stats.json").read_text())
    train_targets = set(rep["merge_stats"].pop("targets"))
    vl = paths["i_adapter"]["lora_modules"]
    rep["lora_module_check"] = {
        "train_targets": len(train_targets),
        "vllm_active": len(vl["active"]),
        "missing_in_vllm": sorted(train_targets - set(vl["active"])),
        "extra_in_vllm": sorted(set(vl["active"]) - train_targets),
        "lora_wrapped_outside_decoder": vl["outside_decoder"],
        "train_zero_delta": rep["merge_stats"]["zero_delta"],
    }
    rep["lora_module_check"]["ok"] = bool(
        train_targets
        and set(vl["active"]) == train_targets
        and not vl["outside_decoder"]
        and not rep["merge_stats"]["zero_delta"]
    )
    if "iii_fsdp" in paths:
        ia = rep["tf_logprob_absdiff"]["i_adapter~iii_fsdp"]
        ib = rep["tf_logprob_absdiff"]["ii_merged~iii_fsdp"]
        rep["gate_adapter_not_worse"] = bool(ia["mean"] <= ib["mean"] and ia["p99"] <= ib["p99"])
    else:  # adapter-vs-merged only (no training-side forward): the gate does not apply
        rep["gate_adapter_not_worse"] = None
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    if rep["gate_adapter_not_worse"] is False or not rep["lora_module_check"]["ok"]:
        raise SystemExit("PARITY FAILED: adapter path worse than merged vs FSDP, or LoRA module coverage mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["base", "lora", "vllm", "compare"])
    ap.add_argument("out")
    ap.add_argument("--path", choices=["adapter", "merged"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--rank", type=int, default=320)
    ap.add_argument("--alpha", type=int, default=640)
    ap.add_argument("--b-std", type=float, default=2e-4)
    ap.add_argument("--adapter", help="trained PEFT adapter dir (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--merge-only", action="store_true", help="lora stage: CPU merge rounding stats only")
    ap.add_argument("--skip-fsdp", action="store_true", help="lora stage: save adapter + merged model, no (iii)")
    ap.add_argument("--max-new-tokens", type=int, default=512, help="greedy agreement compares this prefix")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.stage == "base":
        vllm_run(a, "base")
    elif a.stage == "vllm":
        vllm_run(a, a.path)
    elif a.stage == "lora":
        lora_run(a)
    else:
        compare(a)


if __name__ == "__main__":
    main()
