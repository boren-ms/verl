"""export_loop_checkpoint: full-parameter (no LoRA) checkpoints."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_loop_checkpoint.py"
_spec = importlib.util.spec_from_file_location("export_loop_checkpoint", _SCRIPT)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


LOOP = {"depth_map": [0, 0], "depth_lora_rank": 0, "depth_lora_targets": []}


def _write_init(path, state, loop_config=LOOP):
    save_file({k: v.to(torch.bfloat16) for k, v in state.items()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps({"loop_config": loop_config}))


def _state():
    torch.manual_seed(0)
    return {
        "model.embed_tokens.weight": torch.randn(4, 2),
        "model.loop_layers.0.mlp.up_proj.weight": torch.randn(3, 2),
        "model.loop_layers.0.mlp.down_proj.weight": torch.randn(2, 3),
    }


def test_cast_full_rounds_once_and_reports_loop_change(tmp_path):
    init = _state()
    _write_init(tmp_path, init)
    trained = {k: v.to(torch.bfloat16).float() for k, v in init.items()}
    trained["model.loop_layers.0.mlp.up_proj.weight"] = trained["model.loop_layers.0.mlp.up_proj.weight"] * 1.01
    base, report = export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)
    assert all(value.dtype == torch.bfloat16 for value in base.values())
    assert report["init_unchanged_tensors"] == 2
    assert report["loop_rel_change_tensors"] == 1
    assert report["loop_rel_change_max"] == pytest.approx(0.01, rel=1e-3)


def test_cast_full_rejects_changed_frozen_weights(tmp_path):
    init = _state()
    _write_init(tmp_path, init)
    trained = {k: v.to(torch.bfloat16).float() for k, v in init.items()}
    trained["model.embed_tokens.weight"] = trained["model.embed_tokens.weight"] + 1
    with pytest.raises(ValueError, match="only loop_layers train"):
        export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)


def test_cast_full_rejects_peft_keys():
    with pytest.raises(ValueError, match="unexpected PEFT key"):
        export.cast_full({"base_model.model.x.weight": torch.zeros(1)}, torch.bfloat16, None)


def test_init_must_hold_the_same_weights_and_layout(tmp_path):
    trained = {k: v.to(torch.bfloat16).float() for k, v in _state().items()}
    with pytest.raises(ValueError, match="no safetensors"):
        export.cast_full(trained, torch.bfloat16, tmp_path / "missing", LOOP)
    partial = dict(_state())
    partial.pop("model.loop_layers.0.mlp.up_proj.weight")
    _write_init(tmp_path, partial)
    with pytest.raises(ValueError, match="keys differ"):
        export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)
    _write_init(tmp_path, _state(), loop_config={**LOOP, "depth_map": [0, 1]})
    with pytest.raises(ValueError, match="loop_config"):
        export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)


def test_init_mtp_tensors_are_skipped_but_nothing_else(tmp_path):
    # A builder-made compact init keeps the teacher's mtp.*; the HF training model has none.
    trained = {k: v.to(torch.bfloat16).float() for k, v in _state().items()}
    _write_init(tmp_path, {**_state(), "mtp.enorm.weight": torch.ones(2)})
    _, report = export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)
    assert report["init_skipped_mtp_tensors"] == 1 and report["init_unchanged_tensors"] == 3
    _write_init(tmp_path, {**_state(), "model.extra.weight": torch.ones(2)})
    with pytest.raises(ValueError, match="keys differ"):
        export.cast_full(trained, torch.bfloat16, tmp_path, LOOP)
