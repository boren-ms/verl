from vllm_qwen35_audio.quant import language_model_ignored_layers


def test_mapped_names_also_match_unprefixed_language_model_layers():
    ignored = [
        "language_model.model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "embed_tokens_extend.encoder.proj",
    ]
    out = language_model_ignored_layers(ignored)
    assert out[: len(ignored)] == ignored
    assert "model.layers.0.linear_attn.in_proj_b" in out
    assert len(out) == len(ignored) + 1


def test_empty_or_none_unchanged():
    assert language_model_ignored_layers(None) is None
    assert language_model_ignored_layers([]) == []
