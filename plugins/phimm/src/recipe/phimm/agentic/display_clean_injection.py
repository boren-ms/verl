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
"""英文 display 确定性候选；评分门槛和路由均默认关闭。"""

import math
import os
import re

from recipe.phimm.agentic.display_clean import clean_display_body

DISPLAY_SOURCES = tuple(
    f"{name}_display"
    for name in (
        "earnings_org",
        "earnings_sc23",
        "quartr_b2_1st74_org",
        "quartr_b2_1st74_sc23",
        "fisher_org",
        "fisher_sc23",
    )
)
_HEADER = re.compile(
    r"\A(?P<header><src=English><tgt=English>[^\S\n]*\n(?:<READABLE>[^\S\n]*\n)?)"
    r"(?P<body>.*?)(?P<tail>(?:\n?</READABLE>)?\s*)\Z",
    re.DOTALL,
)
_YOU_KNOW = re.compile(r"\byou\s+know\b", re.I)


def clean_options(config):
    return getattr(config, "asr", {}).get("display_clean_injection", {})


def clean_enabled(config):
    return bool(clean_options(config).get("enable", False))


def clean_probes(config):
    options = clean_options(config)
    return bool(options.get("probe", False) or options.get("enable", False))


def eligible_display(config, row):
    options = clean_options(config)
    return (
        row.get("data_source") in options.get("sources", DISPLAY_SOURCES)
        and row.get("data_source") in DISPLAY_SOURCES
        and (row.get("extra_info") or {}).get("language") == "English"
    )


def validate_clean_injection(config):
    """不支持的训练路径直接拒绝，避免合成轨迹使用占位 logprob。"""
    if not clean_enabled(config):
        return
    from omegaconf import OmegaConf

    def select(path, default=None):
        return OmegaConf.select(config, path, default=default)

    cap = float(clean_options(config).get("adv_cap", 0.5))
    if not math.isfinite(cap) or cap <= 0 or not clean_options(config).get("require_positive_delta_lex", True):
        raise ValueError("display_clean_injection requires finite adv_cap > 0 and require_positive_delta_lex=true")
    fusion = select("ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF", "0")
    if os.environ.get("VERL_FUSE_OLD_LOG_PROB_REF", "0") == "1" or str(fusion) == "1":
        raise ValueError("display_clean_injection requires VERL_FUSE_OLD_LOG_PROB_REF=0 (old-logprob override)")
    if (
        select("algorithm.adv_estimator") != "remax"
        or select("algorithm.rollout_correction.bypass_mode", False)
        or select("algorithm.remax_norm_by_rms", False)
        or select("asr.segment_cf.enable", False)
        or select("asr.segment_cf.normalize_per_segment", False)
        or select("opd.fused_old_log_prob", False)
        or bool(select("distillation.teacher_models.teacher_model.model_path"))
        or select("distillation.enabled", False)
        or not select("actor_rollout_ref.rollout.calculate_log_probs", False)
        or select("actor_rollout_ref.rollout.n") != 16
        or select("actor_rollout_ref.actor.policy_loss.loss_mode") != "gspo"
        or select("trainer.v1.trainer_mode", "sync") != "sync"
    ):
        raise ValueError(
            "display_clean_injection requires sync ReMax + GSPO, n=16, recomputed old logprobs; no CF/RMS/OPD"
        )


def clean_candidate(tokenizer, outputs, texts, response_length):
    """仅改正文，保留各段 header 和末尾 special stop IDs；任一段超长则整组回退。"""
    diagnostics = dict(eligible=1, triggered=0, guard_rejected=0, too_long=0, header_rejected=0)
    candidates, candidate_ids = [], []
    for output, text in zip(outputs, texts, strict=True):
        match = _HEADER.fullmatch(text)
        if match is None or "<" in match["body"] or ">" in match["body"]:
            diagnostics["header_rejected"] += 1
            return None, diagnostics
        cleaned = clean_display_body(match["body"])
        diagnostics["guard_rejected"] += int(cleaned.guard_rejected)
        diagnostics["triggered"] = max(diagnostics["triggered"], int(cleaned.changed))
        candidate = match["header"] + cleaned.text + match["tail"]
        if not cleaned.changed:
            ids = list(output.response_ids)
        else:
            stop_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int):
                stop_ids.add(eos)
            suffix = []
            for token in reversed(output.response_ids):
                if token not in stop_ids:
                    break
                suffix.insert(0, token)
            ids = tokenizer.encode(candidate, add_special_tokens=False) + suffix
            if tokenizer.decode(ids, skip_special_tokens=True) != candidate:
                diagnostics["header_rejected"] += 1
                return None, diagnostics
        if len(ids) > response_length:
            diagnostics["too_long"] = 1
            return None, diagnostics
        candidates.append(candidate)
        candidate_ids.append(ids)
    if not diagnostics["triggered"]:
        return None, diagnostics
    return {
        "texts": candidates,
        "ids": candidate_ids,
        "extra_fields": [dict(output.extra_fields) for output in outputs],
    }, diagnostics


def lexical_delta(candidate_score, greedy_self_score):
    """同一 baseline 下相减，抵消 lang/fmt 的绝对分常量（通常为 +0.05）。"""
    delta = float(candidate_score) - float(greedy_self_score)
    if not math.isfinite(delta):
        raise ValueError("Non-finite display clean lexical delta")
    return delta


def you_know_count(texts):
    return sum(len(_YOU_KNOW.findall(text)) for text in texts)


def overwrite_injected_log_probs(data):
    """只替换注入物理行；非注入行保留原始 rollout logprob。"""
    import torch

    flags = [bool(extra.get("is_injected_clean", False)) for extra in list(data["extra_fields"])]
    rows = [
        old if flag else rollout
        for flag, old, rollout in zip(
            flags, data["old_log_probs"].unbind(), data["rollout_log_probs"].unbind(), strict=True
        )
    ]
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def clamp_injected_advantages(data, cap, is_padding):
    """在标准 ReMax/rollout correction 之后截断实际 advantage，不改其余行。"""
    import torch

    rows, values, clamped = [], [], []
    for row, mask, extra, padding in zip(
        data["advantages"].unbind(),
        data["response_mask"].unbind(),
        list(data["extra_fields"]),
        is_padding,
        strict=True,
    ):
        if extra.get("is_injected_clean", False) and not padding:
            active = mask.bool()
            if active.any():
                values.append(row[active].clamp(0, cap).mean().item())
                clamped.append(((row[active] < 0) | (row[active] > cap)).float().mean().item())
            row = torch.where(active, row.clamp(0, cap), torch.zeros_like(row))
        rows.append(row)
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged), values, clamped
