"""Real vLLM LoRA wiring for Qwen3.5-Audio with no module excluded from LoRA (CPU, no engine, no GPU).

Each case runs in fresh subprocesses (one per TP rank, gloo) that:

- call the production ``vllm_qwen35_audio.plugin.register()`` (the vLLM general-plugin entry point),
- build a tiny 24-layer model (18 GatedDeltaNet + 6 full attention, full_attention_interval=4) of real
  vLLM linear layers as a ``Qwen3_5AudioForCausalLM`` subclass (production ``packed_modules_mapping`` /
  ``hf_to_vllm_mapper``),
- wrap it with vLLM's ``LRUCacheLoRAModelManager`` and load adapters through verl's hijacked
  ``LRUCacheWorkerLoRAManager._load_adapter`` (``TensorLoRARequest``, peft names as collect_lora_params),
- activate them and read back the stacked LoRA buffers.

Checks: every LoRA-capable layer is wrapped (132 wrappers, incl. ``in_proj_qkvz`` / ``in_proj_ba`` /
``conv1d``) and the 132 trained HF modules all load; exact per-slice weights for every wrapper at TP=1
and for ``in_proj_qkvz`` at TP=2 (plain and fully sharded); z slice empty for qkv-only adapters
(the absent packed group); an adapter that also holds in_proj_z / in_proj_b / in_proj_a gets every one of
them mounted with exact weights; z-only adapters; slot reuse (z -> no z) clears z; dummy LoRA
warmup; the loader raises on an adapter module without a LoRA layer, on a name below a plain linear wrapper,
on half a LoRA (A or B missing), on a packed owner given together with its sub-module and on a conv1d LoRA
(its conv kernel is read directly, so the delta could never apply); under a fused MoE layer only the expert
ids / sub-modules it loads pass (unknown sub-module, out-of-range expert id, experts.base_layer under a 2D layer
raise), and a 3D MoE layer takes only the complete experts + experts.base_layer pair.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

NUM_LAYERS = 24
H, K, V, NV, INTER = 16, 4, 8, 2, 12  # hidden, key_dim, value_dim, num_v_heads, intermediate
HEADS, KV_HEADS, HEAD_DIM = 2, 2, 4
R = 8  # adapter rank == max_lora_rank (so fully-sharded A slicing needs no padding)
ALPHA = 16
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
TARGET = r"model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(world: int, fully_sharded: bool, case: str = "main") -> list[dict]:
    port = _free_port()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, str(world), str(rank), str(port), str(int(fully_sharded)), case],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        for rank in range(world)
    ]
    results = []
    for p in procs:
        out, _ = p.communicate(timeout=600)
        assert p.returncode == 0, out[-6000:]
        line = [x for x in out.splitlines() if x.startswith("RESULT ")][-1]
        results.append(json.loads(line[len("RESULT ") :]))
    return results


@pytest.fixture(scope="module", autouse=True)
def _need_vllm():
    pytest.importorskip("vllm")
    pytest.importorskip("verl.utils.vllm.utils")


@pytest.mark.parametrize("world,fully_sharded", [(1, False), (1, True), (2, False), (2, True)])
def test_real_manager_wiring(world, fully_sharded):
    for res in _run(world, fully_sharded):
        assert res["hf_modules_consumed"] == 132
        assert res["wrappers"] == 132
        assert res["all_modules_consumed"] == 132 + 18 * 3  # + in_proj_z / in_proj_b / in_proj_a
        assert len(res["loader_errors"]) == 8
        assert all(e.startswith("ValueError") for e in res["loader_errors"].values()), res["loader_errors"]
        assert "conv1d: vLLM cannot apply this LoRA" in res["loader_errors"]["conv1d"]
        moe = res["moe_loader"]
        assert moe["known"] == "ok", moe
        # this model's hf_to_vllm_mapper strips "base_layer.", so experts.base_layer collides with experts / is
        # read as experts itself: every base_layer case must be rejected, never silently dropped
        for case, name in [
            ("unknown_sub", "experts.0.unknown"),
            ("expert_out_of_range", "experts.99.gate_proj"),
            ("2d_with_base_layer", "a 2D MoE LoRA layer loads only per-expert names"),
            ("2d_base_layer_only", "a 2D MoE LoRA layer loads only per-expert names"),
            ("3d_pair", "experts.base_layer.lora_A.weight"),
            ("3d_base_layer_only", "experts.base_layer (gate_up_proj)"),
            ("3d_with_2d_names", "experts.base_layer.lora_A.weight"),
        ]:
            assert moe[case].startswith("ValueError") and name in moe[case], (case, moe[case])
        assert res["checks_passed"] > 0
        sharded = fully_sharded and world > 1
        assert res["qkvz_class"] == (
            "MergedColumnParallelLinearWithShardedLoRA" if sharded else "MergedColumnParallelLinearWithLoRA"
        )


# ----------------------------------------------------------------------------------- worker


def _layer_is_full(i: int) -> bool:
    return (i + 1) % 4 == 0


def _hf_out_in(i: int) -> dict:
    """HF trained module -> (out_features, in_features)."""
    p = f"model.layers.{i}"
    d = {f"{p}.mlp.gate_proj": (INTER, H), f"{p}.mlp.up_proj": (INTER, H), f"{p}.mlp.down_proj": (H, INTER)}
    if _layer_is_full(i):
        d |= {
            f"{p}.self_attn.q_proj": (HEADS * HEAD_DIM, H),
            f"{p}.self_attn.k_proj": (KV_HEADS * HEAD_DIM, H),
            f"{p}.self_attn.v_proj": (KV_HEADS * HEAD_DIM, H),
            f"{p}.self_attn.o_proj": (H, HEADS * HEAD_DIM),
        }
    else:
        d |= {f"{p}.linear_attn.in_proj_qkv": (2 * K + V, H), f"{p}.linear_attn.out_proj": (H, V)}
    return d


def _worker(world: int, rank: int, port: int, fully_sharded: bool) -> dict:  # noqa: C901
    import re

    import torch
    import vllm.lora.lora_model as lora_model_mod
    import vllm.lora.lora_weights as lora_weights_mod
    import vllm.lora.model_manager as mm_mod
    from torch import nn

    # CPU-only process: no pinned host memory
    lora_model_mod.PIN_MEMORY = False
    lora_weights_mod.PIN_MEMORY = False
    mm_mod.PIN_MEMORY = False

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.lora import LoRAConfig
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.lora.model_manager import LRUCacheLoRAModelManager
    from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm_qwen35_audio import plugin

    from verl.utils.vllm.utils import TensorLoRARequest, VLLMHijack

    plugin.register()  # production vLLM general-plugin entry point (installs the model compat shims)
    from vllm_qwen35_audio.qwen3_5_audio import Qwen3_5AudioForCausalLM

    VLLMHijack.hijack()

    if world > 1:  # CPU-only TP group: gloo CPU communicator instead of NCCL
        from vllm.platforms import current_platform

        current_platform.get_device_communicator_cls = (
            lambda: "vllm.distributed.device_communicators.cpu_communicator.CpuCommunicator"
        )

    vcfg = VllmConfig()
    ctx = set_current_vllm_config(vcfg)
    ctx.__enter__()
    init_distributed_environment(
        world_size=world,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
        backend="gloo",
    )
    initialize_model_parallel(tensor_model_parallel_size=world)

    def build_layers(model: nn.Module, qkvz_slices: list[int]) -> None:
        from transformers import PretrainedConfig

        model.config = PretrainedConfig()
        lm = nn.Module()
        lm.model = nn.Module()
        layers = nn.ModuleList()
        for i in range(NUM_LAYERS):
            layer = nn.Module()
            if _layer_is_full(i):
                attn = nn.Module()
                attn.qkv_proj = QKVParallelLinear(H, HEAD_DIM, HEADS, KV_HEADS, bias=False)
                attn.o_proj = RowParallelLinear(HEADS * HEAD_DIM, H, bias=False)
                layer.self_attn = attn
            else:
                la = nn.Module()
                la.in_proj_qkvz = MergedColumnParallelLinear(H, qkvz_slices, bias=False)
                la.in_proj_ba = MergedColumnParallelLinear(H, [NV, NV], bias=False)
                la.conv1d = ColumnParallelLinear(4, 2 * K + V, bias=False)
                la.conv1d.weight.data = la.conv1d.weight.data.unsqueeze(1)  # conv kernel shape, as vLLM's GDN
                la.out_proj = RowParallelLinear(V, H, bias=False)
                layer.linear_attn = la
            mlp = nn.Module()
            mlp.gate_up_proj = MergedColumnParallelLinear(H, [INTER, INTER], bias=False)
            mlp.down_proj = RowParallelLinear(INTER, H, bias=False)
            layer.mlp = mlp
            layers.append(layer)
        lm.model.layers = layers
        model.language_model = lm

    class TinyQwen35Audio(Qwen3_5AudioForCausalLM):
        def __init__(self):
            nn.Module.__init__(self)
            build_layers(self, [K, K, V, V])

    lcfg = LoRAConfig(
        max_lora_rank=R, max_loras=1, max_cpu_loras=4, fully_sharded_loras=fully_sharded, lora_dtype=torch.float32
    )

    def manager(model):
        return LRUCacheLoRAModelManager(model, 4, 64, 32, lcfg, torch.device("cpu"), vcfg)

    class FakeWorker:
        """The attributes verl's hijacked ``_load_adapter`` reads from LRUCacheWorkerLoRAManager."""

        def __init__(self, mgr):
            self._adapter_manager = mgr
            self.lora_config = lcfg
            self._lora_model_cls = lora_model_mod.LoRAModel
            self.vocab_size = 32
            self.max_position_embeddings = 64

    load_adapter = LRUCacheWorkerLoRAManager._load_adapter  # verl's hijack__load_adapter

    g = torch.Generator().manual_seed(0)
    hf = {}
    for i in range(NUM_LAYERS):
        hf |= _hf_out_in(i)
    assert all(re.match(TARGET, n) for n in hf) and len(hf) == 132

    def adapter(names, seed):
        g.manual_seed(seed)
        t = {}
        for n in names:
            out, inp = hf.get(n) or ((NV, H) if n.endswith(("in_proj_b", "in_proj_a")) else (V, H))  # in_proj_z
            t[f"base_model.model.{n}.lora_A.weight"] = torch.randn(R, inp, generator=g)
            t[f"base_model.model.{n}.lora_B.weight"] = torch.randn(out, R, generator=g)
        return t

    def request(tensors, lora_id):
        cfg = {"r": R, "lora_alpha": ALPHA, "target_modules": TARGET, "bias": "none", "peft_type": "LORA"}
        return TensorLoRARequest(
            lora_name=f"t{lora_id}",
            lora_int_id=lora_id,
            lora_path="/t",
            peft_config=cfg,
            # vLLM folds the scaling into lora_b in place (LoRALayerWeights.optimize); keep ours intact
            lora_tensors={k: v.clone() for k, v in tensors.items()},
        )

    def load_and_activate(mgr, tensors, lora_id):
        lora = load_adapter(FakeWorker(mgr), request(tensors, lora_id))
        mgr.add_adapter(lora)
        mgr.activate_adapter(lora_id)
        return mgr.lora_index_to_id.index(lora_id)

    scale = ALPHA / R
    checks = 0

    def eq(got, want, what):
        nonlocal checks
        assert got.shape == want.shape, (what, tuple(got.shape), tuple(want.shape))
        assert torch.allclose(got.float(), want.float(), atol=1e-6, rtol=0), what
        checks += 1

    def shard_rows(t, n_shards, idx):
        step = t.shape[0] // n_shards
        return t[idx * step : (idx + 1) * step]

    def hf_ab(tensors, layer, sub):
        p = f"base_model.model.model.layers.{layer}.linear_attn.{sub}"
        return tensors[f"{p}.lora_A.weight"], tensors[f"{p}.lora_B.weight"] * scale

    def check_qkvz(mgr, slot, tensors, layer, has_qkv, has_z):
        """Exact stacked buffers of one in_proj_qkvz wrapper (any TP / sharding)."""
        groups = [None] * 3
        if has_qkv:
            a, b = hf_ab(tensors, layer, "in_proj_qkv")
            groups = [(a, b[:K]), (a, b[K : 2 * K]), (a, b[2 * K :])]
        groups.append(hf_ab(tensors, layer, "in_proj_z") if has_z else None)
        check_slices(mgr, slot, f"language_model.model.layers.{layer}.linear_attn.in_proj_qkvz", groups)

    def check_slices(mgr, slot, name, groups):
        """Each slice's stacked A/B equals the HF (A, scaled B) group, or zero for None (TP-sliced)."""
        mod = mgr.modules[name]
        assert mod.n_slices == len(groups), (name, mod.n_slices)
        for i, grp in enumerate(groups):
            a_st = mod.lora_a_stacked[i][slot, 0]
            b_st = mod.lora_b_stacked[i][slot, 0]
            if grp is None:
                eq(a_st, torch.zeros_like(a_st), f"{name} slice{i} A zero")
                eq(b_st, torch.zeros_like(b_st), f"{name} slice{i} B zero")
                continue
            a, b = grp
            want_a = shard_rows(a, world, rank) if (fully_sharded and world > 1) else a
            eq(a_st[: want_a.shape[0], : want_a.shape[1]], want_a, f"{name} slice{i} A")
            want_b = shard_rows(b, world, rank)
            eq(b_st[: want_b.shape[0], : want_b.shape[1]], want_b, f"{name} slice{i} B")

    def consumed(mgr, slot):
        """HF modules whose LoRA sits non-zero in some wrapper slice (packed slices expanded)."""
        out = set()
        for name, mod in mgr.modules.items():
            leaf = name.rpartition(".")[2]
            prefix = name.removeprefix("language_model.").rpartition(".")[0]
            subs = PACKED.get(leaf, ["in_proj_qkv"] * 3 + ["in_proj_z"] if leaf == "in_proj_qkvz" else [leaf])
            assert len(subs) == len(mod.lora_a_stacked), (name, len(mod.lora_a_stacked))
            for sub, a, b in zip(subs, mod.lora_a_stacked, mod.lora_b_stacked, strict=True):
                if bool(a[slot].abs().sum() > 0) and bool(b[slot].abs().sum() > 0):
                    out.add(f"{prefix}.{sub}")
        return out

    res: dict = {}
    gdn = [i for i in range(NUM_LAYERS) if not _layer_is_full(i)]

    # 1) production adapter: the 132 trained modules (no in_proj_z)
    mgr = manager(TinyQwen35Audio())
    res["wrappers"] = len(mgr.modules)
    res["qkvz_class"] = type(mgr.modules["language_model.model.layers.0.linear_attn.in_proj_qkvz"]).__name__
    t_main = adapter(sorted(hf), seed=1)
    slot = load_and_activate(mgr, t_main, 1)
    got = consumed(mgr, slot)
    assert got == set(hf), sorted(set(hf) ^ got)[:8]
    res["hf_modules_consumed"] = len(got)
    for layer in gdn:
        check_qkvz(mgr, slot, t_main, layer, has_qkv=True, has_z=False)
    if world == 1:  # exact buffers of every other wrapper (no TP slicing to model)
        for name, mod in mgr.modules.items():
            leaf = name.rpartition(".")[2]
            if leaf == "in_proj_qkvz":
                continue
            hf_prefix = "base_model.model." + name.removeprefix("language_model.").rpartition(".")[0]
            for i, sub in enumerate(PACKED.get(leaf, [leaf])):
                if f"{hf_prefix}.{sub}.lora_A.weight" not in t_main:  # wrapped but not trained: stays zero
                    eq(mod.lora_b_stacked[i][slot, 0], torch.zeros_like(mod.lora_b_stacked[i][slot, 0]), name)
                    continue
                a = t_main[f"{hf_prefix}.{sub}.lora_A.weight"]
                b = t_main[f"{hf_prefix}.{sub}.lora_B.weight"] * scale
                eq(mod.lora_a_stacked[i][slot, 0][: a.shape[0], : a.shape[1]], a, f"{name}.{sub} A")
                eq(mod.lora_b_stacked[i][slot, 0][: b.shape[0], : b.shape[1]], b, f"{name}.{sub} B")

    # 2) adapter also holding in_proj_z / in_proj_b / in_proj_a: all of them mounted, exact (not a missing
    # group), then 3) slot reuse with a qkv-only adapter clears z, 4) z-only
    extra = [f"model.layers.{i}.linear_attn.{s}" for i in gdn for s in ("in_proj_z", "in_proj_b", "in_proj_a")]
    t_both = adapter(sorted(hf) + extra, seed=2)
    mgr.deactivate_adapter(1)
    slot = load_and_activate(mgr, t_both, 2)
    got = consumed(mgr, slot)
    assert got == set(hf) | set(extra), sorted((set(hf) | set(extra)) ^ got)[:8]
    res["all_modules_consumed"] = len(got)
    for layer in gdn:
        check_qkvz(mgr, slot, t_both, layer, has_qkv=True, has_z=True)
        ba = [hf_ab(t_both, layer, "in_proj_b"), hf_ab(t_both, layer, "in_proj_a")]
        check_slices(mgr, slot, f"language_model.model.layers.{layer}.linear_attn.in_proj_ba", ba)
    mgr.deactivate_adapter(2)
    slot_again = load_and_activate(mgr, t_main, 1)
    assert slot_again == slot
    for layer in gdn:
        check_qkvz(mgr, slot, t_main, layer, has_qkv=True, has_z=False)
    mgr.deactivate_adapter(1)
    z_only = [f"model.layers.{i}.linear_attn.in_proj_z" for i in gdn]
    t_z = adapter(z_only, seed=3)
    slot = load_and_activate(mgr, t_z, 3)
    for layer in gdn:
        check_qkvz(mgr, slot, t_z, layer, has_qkv=False, has_z=True)
    mgr.deactivate_adapter(3)

    # 5) dummy LoRA warmup (one dummy per qkvz slice) activates without error
    dummy = mgr.create_dummy_lora(9, R, getattr(TinyQwen35Audio, "embedding_modules", {}))
    mgr.add_adapter(dummy)
    mgr.activate_adapter(9)
    mgr.deactivate_adapter(9)

    # 6) fail closed in the loader: a module with no LoRA layer, an unknown name below a plain linear wrapper,
    # half a LoRA (A or B missing), a packed owner given together with its sub-module (both dict orders)
    la0 = "base_model.model.model.layers.0.linear_attn"
    owner = {
        f"{la0}.in_proj_qkvz.lora_A.weight": torch.randn(R, H),
        f"{la0}.in_proj_qkvz.lora_B.weight": torch.randn(2 * K + 2 * V, R),
    }
    bad = {
        "no_layer": adapter(sorted(hf) + ["model.layers.0.linear_attn.no_such_proj"], seed=4),
        "below_linear": adapter(sorted(hf) + ["model.layers.0.linear_attn.in_proj_qkvz.unknown"], seed=4),
        "owner_and_sub": t_both | owner,
        "sub_and_owner": owner | t_both,
        # conv1d is wrapped, but vLLM's GDN reads its conv kernel directly: a LoRA on it would never apply
        "conv1d": t_both
        | {f"{la0}.conv1d.lora_A.weight": torch.randn(R, 4), f"{la0}.conv1d.lora_B.weight": torch.randn(2 * K + V, R)},
    }
    for key in ("in_proj_z.lora_A", "in_proj_b.lora_A", "in_proj_a.lora_B"):
        bad[f"no_{key}"] = {k: v for k, v in t_both.items() if k != f"{la0}.{key}.weight"}
    res["loader_errors"] = {}
    for case, tensors in bad.items():
        try:
            load_adapter(FakeWorker(mgr), request(tensors, 5))
            res["loader_errors"][case] = "none"
        except Exception as e:  # noqa: BLE001
            res["loader_errors"][case] = f"{type(e).__name__}: {e}"

    # 7) fused MoE: the loader accepts only expert ids / sub-modules the MoE layer loads (a MoE layer
    # registered in the real manager as vLLM does: packed_modules[experts] = one entry per expert x sub-module)
    from vllm.lora.layers import FusedMoEWithLoRA

    ex = "language_model.model.layers.0.mlp.experts"
    from vllm.lora.layers import FusedMoE3DWithLoRA

    mgr.packed_modules[ex] = [f"{ex}.{e}.{w}" for e in range(2) for w in ("gate_proj", "up_proj", "down_proj")]

    def moe_load(cls, subs):
        mgr.modules[ex] = object.__new__(cls)
        hf = "base_model.model.model.layers.0.mlp.experts"
        moe_t = dict(t_main)
        for sub in subs:
            n = f"{hf}.{sub}" if sub else hf
            moe_t |= {f"{n}.lora_A.weight": torch.randn(R, H), f"{n}.lora_B.weight": torch.randn(H, R)}
        try:
            lora = load_adapter(FakeWorker(mgr), request(moe_t, 6))
            return "ok" if all((f"{ex}.{x}" if x else ex) in lora.loras for x in subs) else "dropped"
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"

    res["moe_loader"] = {
        "known": moe_load(FusedMoEWithLoRA, ["1.down_proj"]),
        "unknown_sub": moe_load(FusedMoEWithLoRA, ["0.unknown"]),
        "expert_out_of_range": moe_load(FusedMoEWithLoRA, ["99.gate_proj"]),
        "2d_with_base_layer": moe_load(FusedMoEWithLoRA, ["1.down_proj", "base_layer"]),
        "2d_base_layer_only": moe_load(FusedMoEWithLoRA, ["base_layer"]),
        "3d_pair": moe_load(FusedMoE3DWithLoRA, ["", "base_layer"]),
        "3d_base_layer_only": moe_load(FusedMoE3DWithLoRA, ["base_layer"]),
        "3d_with_2d_names": moe_load(FusedMoE3DWithLoRA, ["", "base_layer", "1.down_proj"]),
    }
    del mgr.modules[ex], mgr.packed_modules[ex]

    res["checks_passed"] = checks
    ctx.__exit__(None, None, None)
    return res


if __name__ == "__main__":
    world, rank, port, fully = (int(x) for x in sys.argv[1:5])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    print("RESULT " + json.dumps(_worker(world, rank, port, bool(fully))), flush=True)
