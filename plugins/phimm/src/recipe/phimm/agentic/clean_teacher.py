"""Clean-audio teacher signals for noisy-audio ASR training.

Three training modes share the V1 ReMax trainer and its validation entry:

* ``distill``: after the student samples ``y`` on noisy audio, the frozen seed
  (the vLLM base weights with the LoRA adapter disabled) scores the same ``y``
  given the paired clean audio. The per-token reward is the sampled-token
  reverse KL ``r_t = log p_teacher(y_t | clean, y_<t) - log p_student(y_t | noisy, y_<t)``
  and the actor advantage becomes ``wer_weight * A_remax + distill_coef * r_t``.
* ``sft``: the training response is the formatted reference instead of a sample
  and every response token has advantage 1. With ``policy_loss.loss_mode=gpg``
  (``-log_prob * advantage``) this is teacher-forced cross-entropy.
* ``off``: unchanged ReMax.

In ``sft`` mode the actor can also be pulled towards clean-audio features: when
``actor.fsdp_config.feature_consistency`` is set, every training sample carries
the paired clean recording's audio features under ``clean_*`` keys
(``paired_audio_keys``) and the engine adds ``coef * (1 - cos)`` between the
trained encoder's noisy-audio output and the frozen seed encoder's clean-audio
output (``verl.workers.engine.fsdp.feature_consistency``).

The functions below are pure so that pairing and reward arithmetic can be unit
tested without GPUs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

MODES = ("off", "distill", "sft")
TEACHER_FIELD = "asr_teacher_clean_logprobs"


def _get(node, key, default=None):
    if node is None:
        return default
    if hasattr(node, "get"):
        return node.get(key, default)
    return getattr(node, key, default)


def check_frozen_teacher(config) -> None:
    """Distillation scores with the vLLM base weights (LoRA disabled), so the LoRA must stay an unmerged adapter."""
    model = _get(_get(config, "actor_rollout_ref"), "model")
    if model is None:
        return
    lora = _get(model, "lora")
    rank = max(int(_get(model, "lora_rank", 0) or 0), int(_get(lora, "rank", 0) or 0))
    if rank <= 0 or _get(lora, "merge", False):
        raise ValueError(
            "asr.clean_teacher.mode=distill needs an unmerged LoRA adapter (lora_rank > 0, lora.merge=false): "
            "the frozen seed teacher is the vLLM base with the adapter disabled"
        )


def teacher_options(config) -> dict:
    """Validated ``asr.clean_teacher`` options."""
    asr = (config.get("asr") if hasattr(config, "get") else getattr(config, "asr", None)) or {}
    options = dict((asr.get("clean_teacher") if hasattr(asr, "get") else getattr(asr, "clean_teacher", None)) or {})
    mode = options.get("mode", "off")
    if mode not in MODES:
        raise ValueError(f"asr.clean_teacher.mode must be one of {MODES}, got {mode!r}")
    options["mode"] = mode
    options.setdefault("clean_audio_key", "original_audio_path")
    options.setdefault("wer_weight", 1.0)
    options.setdefault("distill_coef", 1.0)
    options.setdefault("student_logprob", "rollout")
    for key in ("wer_weight", "distill_coef"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"asr.clean_teacher.{key} must be a finite non-negative number")
    if options["student_logprob"] not in ("rollout", "old"):
        raise ValueError("asr.clean_teacher.student_logprob must be 'rollout' or 'old'")
    if mode == "distill" and options["distill_coef"] == 0:
        raise ValueError("distill mode requires a positive distill_coef")
    if mode == "distill":
        check_frozen_teacher(config)
    return options


PAIRED_PREFIX = "clean_"


def paired_audio_keys(config) -> list[tuple[str, str]]:
    """``(multi_modal_inputs key, processor key)`` pairs to fill from the clean recording.

    Empty unless the actor's ``fsdp_config.feature_consistency`` is set; then each
    of its ``inputs`` must be a processor output key with the ``clean_`` prefix,
    and the clean teacher must be in ``sft`` mode (the only mode that trains on
    the reference of the noisy utterance).
    """
    fsdp = _get(_get(_get(config, "actor_rollout_ref"), "actor"), "fsdp_config")
    options = _get(fsdp, "feature_consistency") or {}
    if not options:
        return []
    keys = list(_get(options, "inputs") or [])
    if not keys or any(not isinstance(key, str) or not key.startswith(PAIRED_PREFIX) for key in keys):
        raise ValueError(f"feature_consistency.inputs must be {PAIRED_PREFIX}* processor keys, got {keys!r}")
    if teacher_options(config)["mode"] != "sft":
        raise ValueError(
            "feature_consistency needs asr.clean_teacher.mode=sft (clean features of the trained utterance)"
        )
    return [(key, key[len(PAIRED_PREFIX) :]) for key in keys]


def clean_audio_row(row: Mapping, key: str = "original_audio_path") -> dict:
    """Return a loader row that points at the paired clean recording.

    The noisy row keeps its own audio; only the path recorded by the simulator
    (``original_audio_path``, carried in ``extra_info``) is used. Inline audio
    fields are deliberately not copied so the noisy waveform can never leak
    into the teacher input.
    """
    extra = row.get("extra_info") or {}
    path = extra.get(key) if isinstance(extra, Mapping) else None
    if path is None:
        path = row.get(key)
    if not isinstance(path, str) or not path:
        raise ValueError(f"Clean teacher requires a non-empty {key!r} for row {extra.get('id', row.get('id'))!r}")
    noisy = row.get("audio_path")
    if isinstance(noisy, str) and noisy == path:
        raise ValueError(f"Clean audio path equals the noisy audio path: {path}")
    return {"audio_path": path}


AUDIO_MARKER = "<audio>"


def teacher_prompt_ids(
    tokenizer, prompt_text: str, response_ids: Sequence[int], marker: str = AUDIO_MARKER
) -> list[int]:
    """Token IDs for scoring ``response_ids`` after ``prompt_text``.

    vLLM locates the audio placeholder by searching for ``encode(marker)`` in the
    prompt tokens. When the full prompt is encoded at once, the marker can merge
    with neighbouring text and the search fails; vLLM then decodes the whole
    prompt, substitutes in text and re-encodes it, which also re-tokenizes the
    appended response (sampled responses are not always canonically tokenized).
    Encoding the marker on its own keeps the token search exact so the response
    IDs reach the model unchanged. The text around the marker is encoded
    separately, matching how the placeholder (a special token) splits it.
    """
    if prompt_text.count(marker) != 1:
        raise ValueError(f"Teacher prompt must contain exactly one {marker!r}")
    before, after = prompt_text.split(marker)
    encode = lambda text: list(tokenizer.encode(text, add_special_tokens=False)) if text else []  # noqa: E731
    return encode(before) + encode(marker) + encode(after) + [int(token) for token in response_ids]


def response_prompt_logprobs(
    prompt_ids: Sequence[Sequence[int]],
    prompt_logprobs: Sequence[Sequence[float]],
    response_ids: Sequence[int],
) -> list[float]:
    """Select the response-token log probabilities from a vLLM prompt-logprob pass.

    ``verl.workers.rollout.vllm_rollout.utils.extract_prompt_logprobs`` returns,
    for a prompt of length L, L entries where entry ``j`` scores token ``j + 1``
    and the final entry is a zero-valued pad. The scored prompt is
    ``teacher_prompt + response``, so the response occupies entries
    ``L - 1 - R .. L - 2``. Token IDs are checked so that a shifted slice,
    a different audio expansion, or a truncated request fails loudly.
    """
    response = [int(token) for token in response_ids]
    count = len(response)
    if count == 0:
        raise ValueError("Teacher scoring requires a non-empty response")
    if len(prompt_ids) != len(prompt_logprobs):
        raise ValueError("Prompt ids and logprobs have different lengths")
    total = len(prompt_logprobs)
    if total < count + 1:
        raise ValueError(f"Teacher prompt has {total} scored entries for a {count}-token response")
    window = slice(total - 1 - count, total - 1)
    scored_ids = [int(entry[0]) for entry in prompt_ids[window]]
    if scored_ids != response:
        first = next(i for i, (a, b) in enumerate(zip(scored_ids, response, strict=True)) if a != b)
        raise ValueError(
            "Teacher prompt-logprob tokens do not match the sampled response: "
            f"entries={total} response={count} first_mismatch={first} "
            f"scored[{first}:{first + 8}]={scored_ids[first : first + 8]} "
            f"response[{first}:{first + 8}]={response[first : first + 8]} "
            f"scored_tail={[int(e[0]) for e in prompt_ids[-count - 4 :]]}"
        )
    values = [float(entry[0]) for entry in prompt_logprobs[window]]
    if not all(math.isfinite(value) and value <= 1e-4 for value in values):
        raise ValueError("Teacher log probabilities must be finite and non-positive")
    return values


def distill_token_rewards(teacher: torch.Tensor, student: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-token reverse-KL reward on sampled tokens, zero outside the response mask."""
    if teacher.shape != student.shape or teacher.shape != mask.shape:
        raise ValueError(f"Shape mismatch: teacher={teacher.shape} student={student.shape} mask={mask.shape}")
    mask = mask.to(dtype=teacher.dtype)
    return (teacher.detach() - student.detach()) * mask


def combine_advantages(
    wer_advantages: torch.Tensor,
    token_rewards: torch.Tensor,
    mask: torch.Tensor,
    *,
    wer_weight: float,
    distill_coef: float,
) -> torch.Tensor:
    """Per-token advantage used by the policy loss (no discount, no baseline on r_t)."""
    if wer_advantages.shape != token_rewards.shape or wer_advantages.shape != mask.shape:
        raise ValueError("Advantage, reward and mask shapes must match")
    mask = mask.to(dtype=wer_advantages.dtype)
    return (wer_weight * wer_advantages + distill_coef * token_rewards) * mask


def masked_stats(values: torch.Tensor, mask: torch.Tensor, prefix: str) -> dict[str, float]:
    mask = mask.bool()
    selected = values[mask].float()
    if selected.numel() == 0:
        return {}
    return {
        f"{prefix}/mean": selected.mean().item(),
        f"{prefix}/abs_mean": selected.abs().mean().item(),
        f"{prefix}/std": selected.std(unbiased=False).item(),
        f"{prefix}/min": selected.min().item(),
        f"{prefix}/max": selected.max().item(),
    }


def reference_response_ids(chat, tokenizer, messages, prompt_text: str, target: str, apply_kwargs=None) -> list[int]:
    """Tokenize the formatted reference exactly as the native audio SFT dataset does."""
    if not isinstance(target, str) or not target:
        raise ValueError("SFT mode requires a non-empty reward_model.gt_output")
    full = chat.apply_chat_template(
        [*messages, {"role": "assistant", "content": target}],
        add_generation_prompt=False,
        tokenize=False,
        **dict(apply_kwargs or {}),
    )
    if not full.startswith(prompt_text):
        raise ValueError("Chat template changes the prompt when adding the assistant target")
    ids = tokenizer.encode(full[len(prompt_text) :], add_special_tokens=False)
    if not ids:
        raise ValueError("Reference response has no tokens")
    return ids


def oracle_summary(sample_counts: Sequence[tuple[float, float]]) -> dict[str, float]:
    """Best-of-K utterance errors among sampled hypotheses (same reference length)."""
    if not sample_counts:
        raise ValueError("Oracle requires at least one sample")
    refs = {float(ref) for _, ref in sample_counts}
    if len(refs) != 1:
        raise ValueError(f"Samples were scored against different references: {sorted(refs)}")
    errors = [float(err) for err, _ in sample_counts]
    return {
        "oracle_best_err": min(errors),
        "oracle_mean_err": sum(errors) / len(errors),
        "oracle_ref": refs.pop(),
        "oracle_k": float(len(errors)),
    }
