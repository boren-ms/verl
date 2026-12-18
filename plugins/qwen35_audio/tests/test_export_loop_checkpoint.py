"""export_loop_checkpoint: full-parameter (no LoRA) checkpoints."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_loop_checkpoint.py"
_spec = importlib.util.spec_from_file_location("export_loop_checkpoint", _SCRIPT)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


def _state():
    torch.manual_seed(0)
    return {
        "model.embed_tokens.weight": torch.randn(4, 2),
        "model.loop_layers.0.mlp.up_proj.weight": torch.randn(3, 2),
        "model.loop_layers.0.mlp.down_proj.weight": torch.randn(2, 3),
    }


def test_cast_full_rounds_once_and_reports_loop_change(tmp_path):
    init = _state()
    save_file({k: v.to(torch.bfloat16) for k, v in init.items()}, tmp_path / "model.safetensors")
    trained = {k: v.to(torch.bfloat16).float() for k, v in init.items()}
    trained["model.loop_layers.0.mlp.up_proj.weight"] = trained["model.loop_layers.0.mlp.up_proj.weight"] * 1.01
    base, report = export.cast_full(trained, torch.bfloat16, tmp_path)
    assert all(value.dtype == torch.bfloat16 for value in base.values())
    assert report["init_unchanged_tensors"] == 2
    assert report["loop_rel_change_tensors"] == 1
    assert report["loop_rel_change_max"] == pytest.approx(0.01, rel=1e-3)


def test_cast_full_rejects_changed_frozen_weights(tmp_path):
    init = _state()
    save_file({k: v.to(torch.bfloat16) for k, v in init.items()}, tmp_path / "model.safetensors")
    trained = {k: v.to(torch.bfloat16).float() for k, v in init.items()}
    trained["model.embed_tokens.weight"] = trained["model.embed_tokens.weight"] + 1
    with pytest.raises(ValueError, match="only loop_layers train"):
        export.cast_full(trained, torch.bfloat16, tmp_path)


def test_cast_full_rejects_peft_keys():
    with pytest.raises(ValueError, match="unexpected PEFT key"):
        export.cast_full({"base_model.model.x.weight": torch.zeros(1)}, torch.bfloat16, None)
