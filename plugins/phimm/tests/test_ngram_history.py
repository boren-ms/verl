"""Partial-rollout resume keeps the no-repeat n-gram history (async ASR trainers)."""

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from recipe.phimm.agentic import llm_client
from recipe.phimm.agentic.llm_client import (
    NGRAM_HISTORY_PROCESSOR,
    ASRFullyAsyncLLMServerClient,
    check_ngram_history_processor,
)
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient
from verl.workers.rollout.replica import TokenOutput

VOCAB = 7
NGRAM = {"ngram_size": 3, "window_size": 40}


def _logits(sequence):
    """Toy model that always prefers continuing a cycle, so n-gram bans fire often."""
    target = (sequence[-1] + 1) % VOCAB
    return torch.tensor([-float((token - target) % VOCAB) for token in range(VOCAB)])


def _client(cls):
    client = object.__new__(cls)
    client.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(response_length=60)))
    return client


def _install_server(monkeypatch, make_processor, abort_every):
    """Fake vLLM server: greedy decode with the per-request processor, abort every N tokens."""
    calls = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        assert llm_client._PROMPT_LENGTH_KEY not in kwargs
        calls.append({"prompt_length": len(prompt_ids), "extra_args": dict(sampling_params.get("extra_args") or {})})
        processor = make_processor(sampling_params)
        output = []
        while len(output) < sampling_params["max_tokens"]:
            if abort_every and len(output) == abort_every:
                return TokenOutput(token_ids=output, log_probs=[0.0] * len(output), stop_reason="aborted")
            logits = _logits(list(prompt_ids) + output)
            if processor is not None:
                logits = processor(list(output), logits)
            output.append(int(torch.argmax(logits)))
        return TokenOutput(token_ids=output, log_probs=[0.0] * len(output), stop_reason="length")

    monkeypatch.setattr(LLMServerClient, "generate", generate)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    return calls


async def _no_sleep(_seconds):
    return None


def _decode(client, prompt_ids):
    params = {"max_tokens": 60, "temperature": 0.0, "extra_args": dict(NGRAM)}
    return asyncio.run(client.generate("r", prompt_ids=prompt_ids, sampling_params=params)).token_ids


def test_client_sends_tokens_generated_before_each_abort(monkeypatch):
    calls = _install_server(monkeypatch, lambda params: None, abort_every=7)
    tokens = _decode(_client(ASRFullyAsyncLLMServerClient), [3, 4])

    assert len(tokens) == 60
    assert "ngram_history" not in calls[0]["extra_args"]
    for index, call in enumerate(calls[1:], start=1):
        assert call["prompt_length"] == 2 + 7 * index
        assert call["extra_args"]["ngram_history"] == tokens[: 7 * index]
        assert call["extra_args"]["ngram_size"] == NGRAM["ngram_size"]


def test_check_requires_history_processor():
    def config(processors):
        return OmegaConf.create(
            {"actor_rollout_ref": {"rollout": {"engine_kwargs": {"vllm": {"logits_processors": processors}}}}}
        )

    check_ngram_history_processor(config([NGRAM_HISTORY_PROCESSOR]))
    check_ngram_history_processor(config([]))
    with pytest.raises(ValueError, match="NGramHistoryPerReqLogitsProcessor"):
        check_ngram_history_processor(config(["vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor"]))


def _vllm_processors():
    pytest.importorskip("vllm.model_executor.models.deepseek_ocr")
    from vllm import SamplingParams
    from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor
    from vllm_qwen35_audio.ngram import NGramHistoryPerReqLogitsProcessor

    def factory(cls):
        adapter = object.__new__(cls)

        def make(params):
            request = SamplingParams(max_tokens=params["max_tokens"], extra_args=params.get("extra_args"))
            cls.validate_params(request)
            return adapter.new_req_logits_processor(request)

        return make

    return factory(NGramPerReqLogitsProcessor), factory(NGramHistoryPerReqLogitsProcessor)


@pytest.mark.parametrize("abort_every", [1, 2, 5, 13])
def test_resumed_decode_matches_uninterrupted_token_by_token(monkeypatch, abort_every):
    upstream, with_history = _vllm_processors()
    prompt = [3, 4]

    _install_server(monkeypatch, upstream, abort_every=0)
    reference = _decode(_client(FullyAsyncLLMServerClient), prompt)
    _install_server(monkeypatch, with_history, abort_every=0)
    assert _decode(_client(ASRFullyAsyncLLMServerClient), prompt) == reference

    _install_server(monkeypatch, with_history, abort_every=abort_every)
    assert _decode(_client(ASRFullyAsyncLLMServerClient), prompt) == reference

    # Control: the stock client loses the history at each resume and decodes differently.
    _install_server(monkeypatch, upstream, abort_every=abort_every)
    assert _decode(_client(FullyAsyncLLMServerClient), prompt) != reference
