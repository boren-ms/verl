# SPDX-License-Identifier: Apache-2.0
"""No-repeat n-gram logits processor that survives partial-rollout resumes."""

from vllm import SamplingParams
from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor
from vllm.v1.sample.logits_processor import RequestLogitsProcessor

NGRAM_HISTORY_KEY = "ngram_history"


class NGramHistoryPerReqLogitsProcessor(NGramPerReqLogitsProcessor):
    """Upstream no-repeat n-gram processor, with an optional carried-over history.

    When an async trainer aborts a request and resumes it, the tokens generated so far
    are resent as part of the prompt and vLLM's ``output_ids`` restart from empty. The
    caller then passes those tokens in ``extra_args["ngram_history"]`` and they are
    prepended here, so the banned set at every position matches an uninterrupted request.
    Without that key the processor is identical to upstream.
    """

    @classmethod
    def validate_params(cls, params: SamplingParams):
        super().validate_params(params)
        history = params.extra_args and params.extra_args.get(NGRAM_HISTORY_KEY)
        if history is not None and not all(isinstance(token, int) for token in history):
            raise ValueError(f"`{NGRAM_HISTORY_KEY}` has to be a list of token ids.")

    def new_req_logits_processor(self, params: SamplingParams) -> RequestLogitsProcessor | None:
        processor = super().new_req_logits_processor(params)
        history = params.extra_args and params.extra_args.get(NGRAM_HISTORY_KEY)
        if processor is None or not history:
            return processor
        history = list(history)

        def with_history(output_ids, logits):
            return processor(history + list(output_ids), logits)

        return with_history
