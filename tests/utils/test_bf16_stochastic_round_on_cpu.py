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
"""Stochastic fp32 -> bf16 rounding used by the experimental ``lora.merge_rounding`` switch."""

import os
import tempfile
import types
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from verl.utils.fsdp_utils import stochastic_round_seed, stochastic_round_to_bf16


def _merged_like(numel=200_000, ulp_frac=0.1, seed=0):
    """W on the bf16 grid plus a LoRA-sized delta (median |dW| ~ ulp_frac ulp)."""
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(numel, generator=g) * 0.02).to(torch.bfloat16).float()
    ulp = w.abs().clamp_min(1e-30) * 2.0**-7
    dw = torch.randn(numel, generator=g) * ulp * ulp_frac / 0.6745
    return w, dw


def _projection(effective, dw):
    return float((effective * dw).sum() / (dw * dw).sum())


def test_stochastic_round_is_unbiased_and_nearest_is_not():
    w, dw = _merged_like()
    x = w + dw
    nearest = x.to(torch.bfloat16).float()
    k = 256
    acc = torch.zeros_like(x, dtype=torch.float64)
    for i in range(k):
        gen = torch.Generator().manual_seed(stochastic_round_seed(0, i, "w"))
        r = stochastic_round_to_bf16(x, gen)
        assert r.dtype == torch.bfloat16
        acc += r.double()
    mean = (acc / k).float()

    # Mean error of SR -> 0; RTN keeps a large systematic error (dead zone).
    sr_err = float((mean - x).norm() / dw.norm())
    rtn_err = float((nearest - x).norm() / dw.norm())
    assert sr_err < 0.15, sr_err
    assert rtn_err > 0.8, rtn_err
    assert rtn_err > 5 * sr_err

    # Projection of the effective delta on dW: RTN shrinks it, SR mean keeps it.
    proj_rtn = _projection(nearest - w, dw)
    proj_sr = _projection(mean - w, dw)
    assert proj_rtn < 0.4, proj_rtn
    assert abs(proj_sr - 1.0) < 0.02, proj_sr

    # Error of the mean decays roughly like 1/sqrt(k).
    acc16 = torch.zeros_like(x, dtype=torch.float64)
    for i in range(16):
        gen = torch.Generator().manual_seed(stochastic_round_seed(0, i, "w"))
        acc16 += stochastic_round_to_bf16(x, gen).double()
    err16 = float(((acc16 / 16).float() - x).norm() / dw.norm())
    assert sr_err < err16 / 2.5, (sr_err, err16)


def test_single_draw_brackets_value():
    w, dw = _merged_like(numel=50_000, seed=1)
    x = w + dw
    r = stochastic_round_to_bf16(x, torch.Generator().manual_seed(3)).float()
    lo = torch.minimum(r, x)
    hi = torch.maximum(r, x)
    # r is one of the bf16 neighbours: |r - x| < 1 bf16 ulp of x.
    ulp = x.abs() * 2.0**-7
    assert bool(((hi - lo) <= ulp * 1.0001).all())


def test_grid_values_and_nonfinite_are_exact():
    x = (torch.randn(10_000) * 3).to(torch.bfloat16).float()
    x[:3] = torch.tensor([float("inf"), float("-inf"), 0.0])
    out = stochastic_round_to_bf16(x, torch.Generator().manual_seed(0))
    assert torch.equal(out.view(torch.int16), x.to(torch.bfloat16).view(torch.int16))

    y = torch.randn(1000)
    y[5] = float("nan")
    out = stochastic_round_to_bf16(y, torch.Generator().manual_seed(0))
    assert torch.isnan(out[5])
    assert bool(torch.isfinite(out[torch.arange(1000) != 5]).all())


def test_seed_is_deterministic_per_sync_and_name():
    x = torch.randn(100_000)
    a = stochastic_round_to_bf16(x, torch.Generator().manual_seed(stochastic_round_seed(7, 3, "layer.w")))
    b = stochastic_round_to_bf16(x, torch.Generator().manual_seed(stochastic_round_seed(7, 3, "layer.w")))
    c = stochastic_round_to_bf16(x, torch.Generator().manual_seed(stochastic_round_seed(7, 4, "layer.w")))
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert not torch.equal(a.view(torch.int16), c.view(torch.int16))
    assert stochastic_round_seed(7, 3, "a") != stochastic_round_seed(7, 3, "b")


def test_chunked_generation_matches_shape(monkeypatch):
    import verl.utils.fsdp_utils as fu

    monkeypatch.setattr(fu, "_SR_CHUNK_NUMEL", 1000)
    x = torch.randn(37, 129)
    out = stochastic_round_to_bf16(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    assert float((out.float() - x).abs().max()) <= float(x.abs().max()) * 2.0**-7


@pytest.fixture(scope="module")
def gloo_group():
    if dist.is_initialized():
        yield
        return
    with tempfile.TemporaryDirectory() as d:
        dist.init_process_group("gloo", init_method=f"file://{os.path.join(d, 'pg')}", rank=0, world_size=1)
        try:
            yield
        finally:
            dist.destroy_process_group()


def _sync_once(monkeypatch, lora_cfg, state, engine_state=None):
    """Run FSDPEngine._merged_lora_per_tensor_param on a 1-rank CPU DTensor state dict."""
    import verl.workers.engine.fsdp.transformer_impl as ti

    @contextmanager
    def _noop(*a, **k):
        yield

    monkeypatch.setattr(ti, "merged_lora_context", _noop)
    monkeypatch.setattr(ti, "normalize_peft_param_name", lambda p: p)
    monkeypatch.setattr(ti, "convert_weight_keys", lambda p, m: p)
    monkeypatch.setattr(ti, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(ti, "log_gpu_memory_usage", lambda *a, **k: None)
    module = SimpleNamespace(state_dict=lambda: dict(state))
    fake = engine_state if engine_state is not None else SimpleNamespace()
    fake.module = module
    fake.model_config = SimpleNamespace(lora=lora_cfg)
    fake._is_offload_param = False
    fake._error_feedback_full_tensor = types.MethodType(ti.FSDPEngine._error_feedback_full_tensor, fake)
    return {k: v.clone() for k, v in ti.FSDPEngine._merged_lora_per_tensor_param(fake)}


def _state():
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, distribute_tensor

    mesh = init_device_mesh("cpu", (1,))
    w, dw = _merged_like(numel=4096, seed=2)
    grid = (torch.randn(64, 64) * 0.1).to(torch.bfloat16).float()
    return {
        "merged.weight": distribute_tensor((w + dw).view(64, 64), mesh, [Replicate()]),
        "grid.weight": distribute_tensor(grid, mesh, [Replicate()]),
        "plain.buffer": torch.arange(5, dtype=torch.float32),
    }


def test_switch_off_is_bitwise_identical_to_plain_cast(gloo_group, monkeypatch):
    state = _state()
    for cfg in ({"merge": True}, {"merge": True, "merge_rounding": "nearest"}):
        out = _sync_once(monkeypatch, cfg, state)
        for name, p in state.items():
            ref = p.full_tensor().to(torch.bfloat16) if hasattr(p, "full_tensor") else p
            assert out[name].dtype == ref.dtype
            assert torch.equal(out[name], ref), name


def test_switch_on_rounds_stochastically_and_consistently(gloo_group, monkeypatch):
    state = _state()
    cfg = {"merge": True, "merge_rounding": "stochastic", "merge_rounding_seed": 11}
    e1, e2 = SimpleNamespace(), SimpleNamespace()
    a0 = _sync_once(monkeypatch, cfg, state, e1)
    b0 = _sync_once(monkeypatch, cfg, state, e2)  # another "rank": same sync index
    a1 = _sync_once(monkeypatch, cfg, state, e1)  # next sync on the same rank
    nearest = state["merged.weight"].full_tensor().to(torch.bfloat16)
    assert a0["merged.weight"].dtype == torch.bfloat16
    assert torch.equal(a0["merged.weight"], b0["merged.weight"])  # ranks agree
    assert not torch.equal(a0["merged.weight"], a1["merged.weight"])  # fresh bits per sync
    assert not torch.equal(a0["merged.weight"], nearest)
    # Values already on the bf16 grid and non-DTensor entries are untouched.
    assert torch.equal(a0["grid.weight"], state["grid.weight"].full_tensor().to(torch.bfloat16))
    assert torch.equal(a0["plain.buffer"], state["plain.buffer"])


def test_invalid_mode_raises(gloo_group, monkeypatch):
    with pytest.raises(ValueError):
        _sync_once(monkeypatch, {"merge": True, "merge_rounding": "floor"}, _state())


def test_merge_dtype_float16_is_plain_fp16_cast(gloo_group, monkeypatch):
    state = _state()
    out = _sync_once(monkeypatch, {"merge": True, "merge_dtype": "float16"}, state)
    ref = state["merged.weight"].full_tensor().to(torch.float16)
    assert out["merged.weight"].dtype == torch.float16
    assert torch.equal(out["merged.weight"], ref)
    with pytest.raises(ValueError):
        _sync_once(monkeypatch, {"merge": True, "merge_dtype": "float16", "merge_rounding": "stochastic"}, state)


def test_error_feedback_first_sync_is_nearest_and_average_is_unbiased(gloo_group, monkeypatch):
    state = _state()
    cfg = {"merge": True, "merge_rounding": "error_feedback"}
    eng = SimpleNamespace()
    x = state["merged.weight"].full_tensor()
    nearest = x.to(torch.bfloat16)
    first = _sync_once(monkeypatch, cfg, state, eng)
    assert torch.equal(first["merged.weight"], nearest)
    assert torch.equal(first["grid.weight"], state["grid.weight"].full_tensor().to(torch.bfloat16))
    assert torch.equal(first["plain.buffer"], state["plain.buffer"])
    sent = [first["merged.weight"].float()]
    for _ in range(63):
        sent.append(_sync_once(monkeypatch, cfg, state, eng)["merged.weight"].float())
    avg = torch.stack(sent).mean(0)
    ulp = x.abs() * 2.0**-7
    # time average converges to x (|avg - x| <= max residual / T), nearest keeps its error
    assert float(((avg - x).abs() / ulp.clamp_min(1e-30)).max()) <= 1.0 / 64 + 1e-3
    assert float((avg - x).norm()) < 0.1 * float((nearest.float() - x).norm())
    # residual stays within half a bf16 ulp of the accumulated value
    res = eng._merge_residuals["merged.weight"]
    assert float((res.abs() / ulp.clamp_min(1e-30)).max()) <= 0.5 + 1e-3
    assert "grid.weight" not in eng._merge_residuals


def _two_rank_worker(rank, world, init_file, out_dir):
    import torch.distributed as dist_
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    import verl.workers.engine.fsdp.transformer_impl as ti

    dist_.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        w, dw = _merged_like(numel=7 * 33, seed=5)  # 7 rows over 2 ranks: uneven shards
        full = (w + dw).view(7, 33)
        dt = distribute_tensor(full, mesh, [Shard(0)])
        eng = SimpleNamespace(_merge_residuals={}, model_config=SimpleNamespace(lora={}))
        a = ti.FSDPEngine._error_feedback_full_tensor(eng, "p", dt)
        b = ti.FSDPEngine._error_feedback_full_tensor(eng, "p", dt)
        torch.save({"a": a, "b": b, "full": full}, os.path.join(out_dir, f"r{rank}.pt"))
    finally:
        dist_.destroy_process_group()


def test_error_feedback_uneven_shards_two_ranks():
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_two_rank_worker, args=(2, os.path.join(d, "pg"), d), nprocs=2, join=True)
        r0, r1 = (torch.load(os.path.join(d, f"r{i}.pt")) for i in range(2))
    nearest = r0["full"].to(torch.bfloat16)
    assert torch.equal(r0["a"], nearest) and torch.equal(r1["a"], nearest)  # first sync == RTN, full shape
    assert torch.equal(r0["b"], r1["b"])  # ranks agree on later syncs
    assert not torch.equal(r0["b"], nearest)


def test_error_feedback_warmup_matches_replayed_syncs(gloo_group, monkeypatch):
    state = _state()
    cold = SimpleNamespace()
    outs = [_sync_once(monkeypatch, {"merge": True, "merge_rounding": "error_feedback"}, state, cold) for _ in range(5)]
    warm = _sync_once(
        monkeypatch, {"merge": True, "merge_rounding": "error_feedback", "merge_ef_warmup_syncs": 5}, state
    )
    assert torch.equal(warm["merged.weight"], outs[-1]["merged.weight"])


def test_merge_skip_pattern_leaves_matching_lora_layers_unmerged():
    peft = pytest.importorskip("peft")
    from verl.utils.fsdp_utils import _merge_or_unmerge_lora_

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = torch.nn.Linear(8, 8, bias=False)
            self.out_proj = torch.nn.Linear(8, 8, bias=False)

    torch.manual_seed(0)
    base = torch.nn.Sequential(Block())
    model = peft.get_peft_model(
        base, peft.LoraConfig(r=2, target_modules=["in_proj_qkv", "out_proj"], init_lora_weights=False)
    )
    w_qkv = model.base_model.model[0].in_proj_qkv.base_layer.weight.clone()
    w_out = model.base_model.model[0].out_proj.base_layer.weight.clone()
    _merge_or_unmerge_lora_(model, merge=True, skip_pattern=r"in_proj_qkv$")
    assert torch.equal(model.base_model.model[0].in_proj_qkv.base_layer.weight, w_qkv)
    assert not torch.equal(model.base_model.model[0].out_proj.base_layer.weight, w_out)
