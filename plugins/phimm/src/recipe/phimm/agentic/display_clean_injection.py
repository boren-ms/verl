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
VERB_SOURCES = tuple(source.removesuffix("_display") for source in DISPLAY_SOURCES)
_HEADER = re.compile(
    r"\A(?P<header><src=English><tgt=English>[^\S\n]*\n(?:<READABLE>[^\S\n]*\n)?)"
    r"(?P<body>.*?)(?P<tail>(?:\n?</READABLE>)?\s*)\Z",
    re.DOTALL,
)
_VERB_HEADER = re.compile(
    r"\A(?P<header><src=English><tgt=English>\n<VERBATIM>\n)"
    r"(?P<body>.*?)(?P<tail>(?:\n?</VERBATIM>)?\s*)\Z",
    re.DOTALL,
)
_YOU_KNOW = re.compile(r"\byou\s+know\b", re.I)


class CleanCandidateRejected(ValueError):
    """候选特有、可安全保留原采样的明确输入拒绝；其他异常继续抛出。"""

    def __init__(self, metric, message):
        super().__init__(message)
        self.metric = metric


def clean_options(config):
    return getattr(config, "asr", {}).get("display_clean_injection", {})


def clean_enabled(config):
    return bool(clean_options(config).get("enable", False))


def clean_probes(config):
    options = clean_options(config)
    return bool(options.get("probe", False) or options.get("enable", False))


def verb_guard_options(config):
    return clean_options(config).get("verb_guard", {})


def verb_guard_enabled(config):
    return bool(verb_guard_options(config).get("enable", False))


def eligible_display(config, row):
    return row.get("data_source") in DISPLAY_SOURCES and (row.get("extra_info") or {}).get("language") == "English"


def eligible_verb(config, row):
    return (
        verb_guard_enabled(config)
        and row.get("data_source") in VERB_SOURCES
        and (row.get("extra_info") or {}).get("language") == "English"
    )


def validate_clean_injection(config):
    """不支持的训练路径直接拒绝，避免合成轨迹使用占位 logprob。"""
    if verb_guard_enabled(config):
        if not clean_enabled(config):
            raise ValueError("display_clean_injection.verb_guard requires display_clean_injection.enable=true")
        neg_cap = float(verb_guard_options(config).get("neg_cap", 0.10))
        if not math.isfinite(neg_cap) or not 0 < neg_cap <= 0.15:
            raise ValueError("display_clean_injection.verb_guard requires finite 0 < neg_cap <= 0.15")
    if not clean_enabled(config):
        return
    from omegaconf import OmegaConf

    def select(path, default=None):
        return OmegaConf.select(config, path, default=default)

    cap = float(clean_options(config).get("adv_cap", 0.5))
    if not math.isfinite(cap) or not 0 < cap <= 0.5:
        raise ValueError("display_clean_injection requires finite 0 < adv_cap <= 0.5")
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


def clean_candidate(tokenizer, outputs, texts, response_length, *, verb=False):
    """仅改正文，保留各段 header 和末尾 special stop IDs；任一段超长则整组回退。"""
    diagnostics = dict(eligible=1, triggered=0, guard_rejected=0, too_long=0, header_rejected=0)
    candidates, candidate_ids = [], []
    for output, text in zip(outputs, texts, strict=True):
        match = (_VERB_HEADER if verb else _HEADER).fullmatch(text)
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


def clamp_injected_advantages(data, cap, is_padding, *, neg_cap=0.10, verb_stats=None):
    """在标准 ReMax/rollout correction 之后截断实际 advantage，不改其余行。"""
    import torch

    rows, values, clamped = [], [], []
    verb_values, verb_clamped = [], []
    for row, mask, extra, padding in zip(
        data["advantages"].unbind(),
        data["response_mask"].unbind(),
        list(data["extra_fields"]),
        is_padding,
        strict=True,
    ):
        if extra.get("is_injected_verb_clean", False):
            active = mask.bool()
            if padding:
                row = torch.zeros_like(row)
            else:
                delta = float(extra["clean_delta_lex"])
                if not math.isfinite(delta) or delta >= 0:
                    raise ValueError("verb clean injection requires finite negative clean_delta_lex")
                advantage = max(-neg_cap, delta)
                if active.any():
                    verb_values.append(advantage)
                    verb_clamped.append(float(delta < -neg_cap))
                row = torch.where(active, torch.full_like(row, advantage), torch.zeros_like(row))
        elif extra.get("is_injected_clean", False) and not padding:
            active = mask.bool()
            if active.any():
                values.append(row[active].clamp(0, cap).mean().item())
                clamped.append(((row[active] < 0) | (row[active] > cap)).float().mean().item())
            row = torch.where(active, row.clamp(0, cap), torch.zeros_like(row))
        rows.append(row)
    if verb_stats is not None:
        verb_stats.update(
            advantage_mean=sum(verb_values) / max(len(verb_values), 1),
            advantage_clamp_frac=sum(verb_clamped) / max(len(verb_clamped), 1),
        )
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged), values, clamped
