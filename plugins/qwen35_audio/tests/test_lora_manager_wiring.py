"""Real vLLM LoRA wiring for Qwen3.5-Audio's packed ``in_proj_qkvz`` (CPU, no engine, no GPU).

Each case runs in fresh subprocesses (one per TP rank, gloo) that:

- call the production ``vllm_qwen35_audio.plugin.register()`` (the vLLM general-plugin entry point),
- build a tiny 24-layer model (18 GatedDeltaNet + 6 full attention, full_attention_interval=4) of real
  vLLM linear layers as a ``Qwen3_5AudioForCausalLM`` subclass (production ``packed_modules_mapping`` /
  ``hf_to_vllm_mapper``),
- wrap it with vLLM's ``LRUCacheLoRAModelManager`` and load adapters through verl's hijacked
  ``LRUCacheWorkerLoRAManager._load_adapter`` (``TensorLoRARequest``, peft names as collect_lora_params),
- activate them and read back the stacked LoRA buffers.

Checks: the 132 trained HF modules land on 96 wrappers (114 / 78 with the old exclusion); exact
per-slice weights for every wrapper at TP=1 and for ``in_proj_qkvz`` at TP=2 (plain and fully sharded);
z slice empty for qkv-only adapters, z-only and both-groups adapters, slot reuse (z -> no z) clears z;
dummy LoRA warmup; the loader raises on an adapter module without a LoRA layer; ``in_proj_qkvz`` stays
excluded for a model that is not Qwen3.5-Audio (Qwen3-Next style single-slice mapping).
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
# adapter rank == max_lora_rank (so fully-sharded A slicing needs no padding); the rank-above-limit
# case reruns the worker with rank 640, above vLLM 0.24's MaxLoRARanks (512), via QKVZ_LORA_RANK.
R = int(os.environ.get("QKVZ_LORA_RANK", "8"))
VLLM_RANK_LIMIT = 512
ALPHA = 16
TARGET = r"model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(world: int, fully_sharded: bool, case: str = "main", rank: int = R) -> list[dict]:
    port = _free_port()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", QKVZ_LORA_RANK=str(rank))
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
        assert res["wrappers"] == 96
        assert res["old_exclusion_consumed"] == 114 and res["old_exclusion_wrappers"] == 78
        assert res["loader_error"].startswith("ValueError")
        assert res["other_model_wraps_qkvz"] is False
        assert res["checks_passed"] > 0
        sharded = fully_sharded and world > 1
        assert res["qkvz_class"] == (
            "MergedColumnParallelLinearWithShardedLoRA" if sharded else "MergedColumnParallelLinearWithLoRA"
        )


@pytest.mark.parametrize("world,fully_sharded", [(1, False), (2, False), (2, True)])
def test_real_manager_wiring_rank_above_vllm_limit(world, fully_sharded):
    """Rank 640 adapter on a LoRAConfig built at vLLM's 512 limit and widened as verl's rollout does."""
    for res in _run(world, fully_sharded, rank=640):
        assert res["max_lora_rank"] == 640
        assert res["literal_rejects_rank"] is True
        assert res["hf_modules_consumed"] == 132 and res["wrappers"] == 96
        assert res["checks_passed"] > 0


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
    from vllm.model_executor.models.interfaces import SupportsLoRA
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

    class TinyQwen3NextLike(nn.Module, SupportsLoRA):
        """Not Qwen3.5-Audio: single interleaved in_proj_qkvz slice (Qwen3-Next mapping)."""

        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
            "in_proj_qkvz": ["in_proj_qkvz"],
            "in_proj_ba": ["in_proj_ba"],
        }
        embedding_modules: dict = {}

        def __init__(self):
            super().__init__()
            build_layers(self, [2 * K + 2 * V])

    lcfg = LoRAConfig(
        max_lora_rank=min(R, VLLM_RANK_LIMIT),
        max_loras=1,
        max_cpu_loras=4,
        fully_sharded_loras=fully_sharded,
        lora_dtype=torch.float32,
    )
    literal_rejects_rank = None
    if R > VLLM_RANK_LIMIT:
        import pickle
        import types

        from verl.workers.rollout.vllm_rollout.utils import widen_vllm_lora_config_rank

        try:
            LoRAConfig(max_lora_rank=R)
            literal_rejects_rank = False
        except Exception:
            literal_rejects_rank = True
        widen_vllm_lora_config_rank(types.SimpleNamespace(lora_config=lcfg), R)
        lcfg = pickle.loads(pickle.dumps(lcfg))  # engine-core processes receive the config by pickle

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
            out, inp = hf.get(n) or (V, H)  # in_proj_z: (value_dim, hidden)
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

    def check_qkvz(mgr, slot, tensors, layer, has_qkv, has_z):
        """Exact stacked buffers of one in_proj_qkvz wrapper (any TP / sharding)."""
        name = f"language_model.model.layers.{layer}.linear_attn.in_proj_qkvz"
        mod = mgr.modules[name]
        assert mod.n_slices == 4, (name, mod.n_slices)
        groups = []
        if has_qkv:
            a = tensors[f"base_model.model.model.layers.{layer}.linear_attn.in_proj_qkv.lora_A.weight"]
            b = tensors[f"base_model.model.model.layers.{layer}.linear_attn.in_proj_qkv.lora_B.weight"] * scale
            groups += [(a, b[:K]), (a, b[K : 2 * K]), (a, b[2 * K :])]
        else:
            groups += [None] * 3
        if has_z:
            a = tensors[f"base_model.model.model.layers.{layer}.linear_attn.in_proj_z.lora_A.weight"]
            b = tensors[f"base_model.model.model.layers.{layer}.linear_attn.in_proj_z.lora_B.weight"] * scale
            groups.append((a, b))
        else:
            groups.append(None)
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
            subs = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}.get(
                leaf, ["in_proj_qkv"] * 3 + ["in_proj_z"] if leaf == "in_proj_qkvz" else [leaf]
            )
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
            subs = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}.get(
                leaf, [leaf]
            )
            for i, sub in enumerate(subs):
                a = t_main[f"{hf_prefix}.{sub}.lora_A.weight"]
                b = t_main[f"{hf_prefix}.{sub}.lora_B.weight"] * scale
                eq(mod.lora_a_stacked[i][slot, 0][: a.shape[0], : a.shape[1]], a, f"{name}.{sub} A")
                eq(mod.lora_b_stacked[i][slot, 0][: b.shape[0], : b.shape[1]], b, f"{name}.{sub} B")

    # 2) both groups present, then 3) slot reuse with a qkv-only adapter clears z, 4) z-only
    with_z = sorted(hf) + [f"model.layers.{i}.linear_attn.in_proj_z" for i in gdn]
    t_both = adapter(with_z, seed=2)
    mgr.deactivate_adapter(1)
    slot = load_and_activate(mgr, t_both, 2)
    for layer in gdn:
        check_qkvz(mgr, slot, t_both, layer, has_qkv=True, has_z=True)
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

    # 6) fail closed: an adapter module with no LoRA layer (excluded in_proj_b) raises in the loader
    t_bad = adapter(sorted(hf) + ["model.layers.0.linear_attn.in_proj_b"], seed=4)
    try:
        load_adapter(FakeWorker(mgr), request(t_bad, 5))
        res["loader_error"] = "none"
    except Exception as e:  # noqa: BLE001
        res["loader_error"] = f"{type(e).__name__}: {e}"

    # 7) old exclusion for reference: the same adapter on a manager that excludes in_proj_qkvz
    orig_filter = plugin.filter_supported_lora_modules
    plugin_excl = plugin._LORA_EXCLUDED_MODULE_SUFFIXES
    try:
        plugin.filter_supported_lora_modules = lambda modules, model=None: [m for m in modules if m not in plugin_excl]
        old = manager(TinyQwen35Audio())
    finally:
        plugin.filter_supported_lora_modules = orig_filter
    res["old_exclusion_wrappers"] = len(old.modules)
    old_lora = lora_model_mod.LoRAModel.from_lora_tensors(
        lora_model_id=6,
        tensors={k: v.clone() for k, v in t_main.items()},
        peft_helper=__import__("vllm.lora.peft_helper", fromlist=["PEFTHelper"]).PEFTHelper.from_dict(
            {"r": R, "lora_alpha": ALPHA, "target_modules": TARGET}
        ),
        device="cpu",
        dtype=torch.float32,
        model_vocab_size=32,
        weights_mapper=TinyQwen35Audio.hf_to_vllm_mapper,
    )
    old.add_adapter(old_lora)
    old.activate_adapter(6)
    res["old_exclusion_consumed"] = len(consumed(old, old.lora_index_to_id.index(6)))

    # 8) scoping: a non-Qwen3.5-Audio model keeps in_proj_qkvz excluded
    other = manager(TinyQwen3NextLike())
    res["other_model_wraps_qkvz"] = any(n.endswith("in_proj_qkvz") for n in other.modules)

    res["checks_passed"] = checks
    res["max_lora_rank"] = lcfg.max_lora_rank
    res["literal_rejects_rank"] = literal_rejects_rank
    ctx.__exit__(None, None, None)
    return res


if __name__ == "__main__":
    world, rank, port, fully = (int(x) for x in sys.argv[1:5])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    print("RESULT " + json.dumps(_worker(world, rank, port, bool(fully))), flush=True)
