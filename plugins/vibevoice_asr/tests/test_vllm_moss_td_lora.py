"""LoRA declarations of the out-of-tree MOSS vLLM model (needs vLLM; skipped otherwise)."""

import pytest

pytest.importorskip("vllm")

from vllm.model_executor.models import supports_lora, supports_multimodal  # noqa: E402
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM  # noqa: E402
from vllm_moss_td.model import MossTranscribeDiarizeForConditionalGeneration as Moss  # noqa: E402


def test_moss_declares_lora_support():
    # vLLM 0.24 ``load_lora_model`` raises "does not support LoRA yet" unless this holds.
    assert supports_lora(Moss)
    assert supports_multimodal(Moss)


def test_packed_and_embedding_modules_match_qwen3_decoder():
    # The decoder is vLLM Qwen3ForCausalLM: the same fused qkv_proj / gate_up_proj and embeddings.
    assert Moss.packed_modules_mapping == Qwen3ForCausalLM.packed_modules_mapping
    assert Moss.embedding_modules == Qwen3ForCausalLM.embedding_modules


def test_mm_mapping_gives_lora_to_the_decoder_only():
    keys = Moss.get_mm_mapping(object.__new__(Moss))
    assert keys.language_model == ["language_model."]
    assert keys.tower_model == ["whisper_encoder."]
    assert keys.connector == ["vq_adaptor."]
    # Tower/connector LoRA needs LoRAConfig.enable_tower_connector_lora (off by default; verl never sets
    # it), so only modules under language_model. get a punica wrapper.
    from vllm.config.lora import LoRAConfig

    assert LoRAConfig.__dataclass_fields__["enable_tower_connector_lora"].default is False


def test_lora_names_map_into_the_decoder():
    # verl sends PEFT names (base_model.model.<HF name>); vLLM maps them with hf_to_vllm_mapper.
    from vllm.lora.utils import parse_fine_tuned_lora_name

    name = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    module, is_a = parse_fine_tuned_lora_name(name, Moss.hf_to_vllm_mapper)
    assert module == "language_model.model.layers.3.self_attn.q_proj" and is_a
    name = "base_model.model.model.language_model.layers.3.mlp.down_proj.lora_B.weight"
    module, is_a = parse_fine_tuned_lora_name(name, Moss.hf_to_vllm_mapper)
    assert module == "language_model.model.layers.3.mlp.down_proj" and not is_a
