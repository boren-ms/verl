"""Layer-subset student builder (D8): layer map, config and tensor identity."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from recipe.phimm.tools.distill_build_student import build, parse_layers, student_key

N_LAYERS = 32
D8_LAYERS = [0, 1, 2, 3, 28, 29, 30, 31]
LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 8


def _teacher(tmp_path):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    gen = torch.Generator().manual_seed(0)
    tensors = {
        "lm_head.weight": torch.randn(7, 4, generator=gen),
        "model.embed_tokens.weight": torch.randn(7, 4, generator=gen),
        "model.norm.weight": torch.randn(4, generator=gen),
        "model.embed_tokens_extend.encoder.layers.3.qkv_proj.weight": torch.randn(4, 4, generator=gen),
        "mtp.layers.0.mlp.weight": torch.randn(4, 4, generator=gen),
    }
    for layer in range(N_LAYERS):
        attention = (
            "self_attn.q_proj.weight" if LAYER_TYPES[layer] == "full_attention" else "linear_attn.in_proj.weight"
        )
        # Each tensor is filled with its teacher layer index, so a wrong map is visible.
        tensors[f"model.layers.{layer}.{attention}"] = torch.full((4, 4), float(layer))
        tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = torch.randn(4, 4, generator=gen).to(torch.bfloat16)
    save_file(tensors, teacher / "model.safetensors", metadata={"format": "pt"})
    config = {"num_hidden_layers": N_LAYERS, "layer_types": LAYER_TYPES, "audio_processor": {"num_hidden_layers": 23}}
    (teacher / "config.json").write_text(json.dumps(config))
    (teacher / "tokenizer.json").write_text("{}")
    return teacher, tensors


def test_d8_layer_map_config_and_identical_weights(tmp_path):
    teacher, tensors = _teacher(tmp_path)
    output = tmp_path / "D8"
    record = build(teacher, output, D8_LAYERS, "D8")

    config = json.loads((output / "config.json").read_text())
    assert config["num_hidden_layers"] == 8
    assert config["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 2
    assert config["audio_processor"]["num_hidden_layers"] == 23  # encoder untouched
    assert (output / "tokenizer.json").exists()
    assert record["层映射"] == {str(i): [layer] for i, layer in enumerate(D8_LAYERS)}

    with safe_open(output / "model.safetensors", framework="pt") as student:
        keys = set(student.keys())
        layers = sorted({int(key.split(".")[2]) for key in keys if key.startswith("model.layers.")})
        assert layers == list(range(8))
        for index, teacher_layer in enumerate(D8_LAYERS):
            for suffix in ("mlp.down_proj.weight",):
                a = student.get_tensor(f"model.layers.{index}.{suffix}")
                b = tensors[f"model.layers.{teacher_layer}.{suffix}"]
                assert a.dtype == b.dtype and torch.equal(a, b)
            attention = "self_attn.q_proj.weight" if index % 4 == 3 else "linear_attn.in_proj.weight"
            assert torch.equal(
                student.get_tensor(f"model.layers.{index}.{attention}"), torch.full((4, 4), teacher_layer)
            )
        for name in (
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.embed_tokens_extend.encoder.layers.3.qkv_proj.weight",
            "mtp.layers.0.mlp.weight",
        ):
            assert torch.equal(student.get_tensor(name), tensors[name])
        assert len(keys) == 5 + 8 * 2


def test_student_key_and_layer_parsing():
    layer_map = {28: 4}
    assert student_key("model.layers.28.mlp.down_proj.weight", layer_map) == "model.layers.4.mlp.down_proj.weight"
    assert student_key("model.layers.5.mlp.down_proj.weight", layer_map) is None
    assert student_key("model.embed_tokens_extend.encoder.layers.5.w", layer_map) == (
        "model.embed_tokens_extend.encoder.layers.5.w"
    )
    assert parse_layers("0,1,2,3,28,29,30,31") == D8_LAYERS
    with pytest.raises(ValueError):
        parse_layers("0,0")


def test_refuses_to_overwrite_and_missing_layers(tmp_path):
    teacher, _ = _teacher(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        build(teacher, tmp_path / "out", D8_LAYERS, "D8")
    with pytest.raises(ValueError):
        build(teacher, tmp_path / "bad", [0, 40], "bad")
