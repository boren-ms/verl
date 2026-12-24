# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Format-header handling for ASR on-policy distillation (OPD) and its RL control.

With ``opd.mask_format_tokens=true`` the student's leading output format header (e.g.
``<src=English><tgt=English>\\n<VERBATIM>\\n``) is masked from ``response_mask``, so neither
the OPD nor the RL loss trains on format tokens. With an OPD teacher (``opd_teacher_path``), it then
scores its own native header followed by the student's body tokens (option d): only body tokens
get teacher log-probs (``recipe.phimm.agentic.opd``).
"""

from __future__ import annotations

import re

from omegaconf import OmegaConf

from recipe.phimm.data.prompts import resolve_language

# Teacher-native format header of the 2609 ASR output (see recipe.phimm.data.prompts).
NATIVE_TEACHER_PREFIX = "<src=English><tgt=English>\n<VERBATIM>\n"
# A leading output header: optional language tags, then one style tag, then an optional newline.
FORMAT_HEADER_REGEX = re.compile(r"(?:<src=[^>\n]+><tgt=[^>\n]+>[^\S\n]*\n)?<(?:VERBATIM|READABLE|LEXICAL)>\n?")
_MAX_FORMAT_TOKENS = 64


def opd_teacher_path(config):
    """The OPD teacher (``distillation.teacher_models.teacher_model.model_path``), or None for RL.

    verl's own distillation stays disabled (``distillation.enabled=false``): no teacher servers
    and no distillation loss; ``recipe.phimm.agentic.opd`` scores and trains instead.
    """
    return OmegaConf.select(config, "distillation.teacher_models.teacher_model.model_path")


def nonzero_training_randomness(config, prefix="") -> list[str]:
    """Inspect nested HF/PEFT configs, including functional dropout settings."""
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if not hasattr(config, "items"):
        return []
    failures = []
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else key
        if hasattr(value, "items") or hasattr(value, "to_dict"):
            failures.extend(nonzero_training_randomness(value, path))
        elif isinstance(value, list | tuple):
            for i, item in enumerate(value):
                failures.extend(nonzero_training_randomness(item, f"{path}.{i}"))
        elif any(term in str(key).lower() for term in ("dropout", "drop_path", "layerdrop", "pdrop")):
            if isinstance(value, int | float) and value != 0:
                failures.append(path)
    return failures


def opd_fused_old_log_prob(config) -> bool:
    """Whether ``opd.fused_old_log_prob`` is set: skip the old log-prob forward, the actor update
    computes it (``recipe.phimm.agentic.opd.opd_ppo_loss``). Only valid when pi_old = pi_theta for the
    whole update, which this checks."""
    opd = OmegaConf.select(config, "opd.fused_old_log_prob", default=False)
    if not opd:
        return False
    actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
    correction = OmegaConf.select(config, "algorithm.rollout_correction") or {}
    checks = {
        "an OPD teacher": bool(opd_teacher_path(config)),
        "actor.ppo_epochs == 1": actor.ppo_epochs == 1,
        "one mini-batch per step (actor.ppo_mini_batch_size == data.train_batch_size)": (
            actor.ppo_mini_batch_size == config.data.train_batch_size
        ),
        "trainer.v1.<trainer_mode>.parameter_sync_step == 1": (
            OmegaConf.select(config, f"trainer.v1.{config.trainer.v1.trainer_mode}.parameter_sync_step") in (None, 1)
        ),
        "rollout.calculate_log_probs": bool(rollout.calculate_log_probs),
        # actor/entropy comes from the update forward instead of the old log-prob forward.
        "actor.calculate_entropy with entropy_coeff 0": bool(actor.get("calculate_entropy", False))
        and actor.get("entropy_coeff", 0) == 0,
        "rollout_correction without bypass, rejection sampling or batch normalization": not (
            correction.get("bypass_mode", False)
            or correction.get("rollout_rs", None) is not None
            or correction.get("rollout_is_batch_normalize", False)
        ),
    }
    overrides = OmegaConf.select(config, "actor_rollout_ref.model.override_config") or {}
    checks["zero training dropout in model overrides"] = not nonzero_training_randomness(overrides)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"opd.fused_old_log_prob requires: {', '.join(failed)}")
    return True


def mask_format_tokens(config) -> bool:
    """Whether ``opd.mask_format_tokens`` is set (absent: the pre-OPD behavior)."""
    opd = config.get("opd", None) if hasattr(config, "get") else getattr(config, "opd", None)
    return bool((opd or {}).get("mask_format_tokens", False))


def format_header_split(tokenizer, response_ids) -> tuple[int, str]:
    """Split a response into its leading format header tokens and the body.

    Returns ``(format_len, leftover)``: the first ``format_len`` response tokens carry the
    header (at most 64 tokens) and ``leftover`` is the body text that the last of them also
    carries. BPE often merges the header's closing ``>`` with the first body characters
    (``<VERBATIM>In`` -> ``... 'IM', '>In'``); that token belongs to the header span, so it is
    masked from the loss, and its body part (``"In"``) is returned for the teacher's prompt.
    Returns ``(0, "")`` when the response does not start with a header.
    """
    best = (0, "", 0)  # (tokens, leftover, matched header chars)
    for k in range(1, min(len(response_ids), _MAX_FORMAT_TOKENS) + 1):
        text = tokenizer.decode(list(response_ids[:k]), skip_special_tokens=False)
        match = FORMAT_HEADER_REGEX.match(text)
        if match is None:
            continue
        if match.end() == len(text):
            best = (k, "", match.end())  # the header ends exactly at a token boundary
            continue
        # This token runs past the header: it straddles header and body, unless a shorter
        # prefix already matched the whole header.
        if match.end() > best[2]:
            best = (k, text[match.end() :], match.end())
        break
    return best[0], best[1]


def teacher_prefix_ids(tokenizer, leftover: str, *, language=None, locale=None) -> list[int]:
    """Option (d): the tokens the teacher sees in place of the student's format header.

    Its native header, then the body text inside the last header token (e.g. "In" of '>In'),
    re-encoded; the student's body tokens follow. Missing metadata retains English.
    Locale IDs resolve to native language labels (e.g. sr-Cyrl-RS to Serbian);
    script instructions remain in the shared input prompt, not invented header tags.
    """
    language = resolve_language(language or locale or "English")
    prefix = tokenizer.encode(f"<src={language}><tgt={language}>\n<VERBATIM>\n", add_special_tokens=False)
    return prefix + (tokenizer.encode(leftover, add_special_tokens=False) if leftover else [])
