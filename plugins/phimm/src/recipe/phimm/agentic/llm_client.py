"""LLM server clients for ASR rollouts on the async V1 trainers."""

from typing import Any

from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient

NGRAM_HISTORY_PROCESSOR = "vllm_qwen35_audio.ngram:NGramHistoryPerReqLogitsProcessor"
_PROMPT_LENGTH_KEY = "asr_original_prompt_length"


class _NGramHistoryClient(LLMServerClient):
    """Pass tokens generated before an abort to the no-repeat n-gram processor.

    ``FullyAsyncLLMServerClient`` resumes an aborted request by resending prompt plus
    generated tokens as the new prompt. vLLM's n-gram processor only looks at output
    tokens, so without this the no-repeat history would restart at every resume.
    """

    async def generate(self, request_id, *, prompt_ids, sampling_params: dict[str, Any], **kwargs):
        prompt_length = kwargs.pop(_PROMPT_LENGTH_KEY, None)
        extra_args = sampling_params.get("extra_args") or {}
        if prompt_length is not None and len(prompt_ids) > prompt_length and extra_args.get("ngram_size"):
            extra_args = {**extra_args, "ngram_history": list(prompt_ids[prompt_length:])}
            sampling_params = {**sampling_params, "extra_args": extra_args}
        return await super().generate(request_id, prompt_ids=prompt_ids, sampling_params=sampling_params, **kwargs)


class ASRFullyAsyncLLMServerClient(FullyAsyncLLMServerClient, _NGramHistoryClient):
    """Abort-resume client whose resumed requests keep the n-gram history.

    MRO: this class -> FullyAsyncLLMServerClient (resume loop) -> _NGramHistoryClient
    (per attempt) -> LLMServerClient (server call).
    """

    async def generate(self, request_id, *, prompt_ids, **kwargs):
        kwargs[_PROMPT_LENGTH_KEY] = len(prompt_ids)
        return await super().generate(request_id, prompt_ids=prompt_ids, **kwargs)


def check_ngram_history_processor(config) -> None:
    """Fail fast when partial rollout would silently drop the n-gram history."""
    vllm_kwargs = config.actor_rollout_ref.rollout.get("engine_kwargs", {}).get("vllm", {}) or {}
    processors = list(vllm_kwargs.get("logits_processors", None) or [])
    ngram_processors = [name for name in processors if "NGram" in str(name)]
    if ngram_processors and ngram_processors != [NGRAM_HISTORY_PROCESSOR]:
        raise ValueError(
            f"Async ASR rollout resumes aborted requests; use logits processor {NGRAM_HISTORY_PROCESSOR} "
            f"instead of {ngram_processors} so the no-repeat n-gram history survives a resume."
        )
