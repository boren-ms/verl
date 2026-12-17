"""Profiling only: per-request vLLM generation trace, enabled by ASR_GEN_TRACE_DIR.

Set ASR_GEN_TRACE_TOKENS (any non-empty value) to also keep response token ids (repetition audits).

Context variables live here, not in the Ray actor module, so that actor classes
stay serializable (ContextVar objects cannot be pickled by value).
"""

import contextvars
import json
import os

KIND = contextvars.ContextVar("asr_trace_kind", default=None)
PROMPT = contextvars.ContextVar("asr_trace_prompt", default=(None, None))


def record(**fields):
    """Append one JSON line per vLLM request when ASR_GEN_TRACE_DIR is set."""
    directory = os.environ.get("ASR_GEN_TRACE_DIR")
    if not directory:
        return
    for key, value in fields.items():
        if hasattr(value, "item"):
            fields[key] = value.item()
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"gen-{os.uname().nodename}-{os.getpid()}.jsonl"), "a") as handle:
        handle.write(json.dumps(fields, default=str) + "\n")


def keep_tokens() -> bool:
    return bool(os.environ.get("ASR_GEN_TRACE_TOKENS"))
