"""ASR 训练的可选负侧 cap 与只读循环指标，不修改奖励或基线。"""

from math import isfinite

import torch


def validate_advantage_floor(floor):
    """只接受关闭状态或有限负数，避免误截正侧。"""
    if floor is not None and (isinstance(floor, bool) or not isfinite(floor) or floor >= 0):
        raise ValueError("asr.advantage_floor must be null or a finite negative number")


def transform_advantages(advantages, response_mask, padding, *, floor=None):
    """仅截有效正文 token 的负侧优势，统计排除 padding 与 loss mask 为零的 token。"""
    validate_advantage_floor(floor)
    if advantages.shape != response_mask.shape or len(padding) != len(advantages):
        raise ValueError("Advantage cap requires aligned advantages, masks and padding")
    valid = response_mask.bool() & ~torch.as_tensor(padding, device=advantages.device, dtype=torch.bool).unsqueeze(-1)
    before = advantages[valid]
    if not torch.isfinite(before).all():
        raise ValueError("Nonfinite valid advantages before negative cap")
    changed = valid & (advantages < floor) if floor is not None else torch.zeros_like(valid)
    output = torch.where(changed, advantages.clamp_min(floor), advantages) if floor is not None else advantages
    after = output[valid]
    count = before.numel()
    metrics = {"asr_adv/valid_tokens": count, "asr_adv/clipped_fraction": changed.sum().item() / max(count, 1)}
    for label, values in (("before", before), ("after", after)):
        metrics[f"asr_adv/{label}_positive_fraction"] = (values > 0).sum().item() / max(count, 1)
        metrics[f"asr_adv/{label}_negative_fraction"] = (values < 0).sum().item() / max(count, 1)
        metrics[f"asr_adv/{label}_zero_fraction"] = (values == 0).sum().item() / max(count, 1)
        metrics[f"asr_adv/{label}_min"] = values.min().item() if count else 0.0
        metrics[f"asr_adv/{label}_max"] = values.max().item() if count else 0.0
    return output, metrics


def response_loop_metrics(response_ids):
    """沿用 A1 的完整生成 token-ID 5-gram 重复率和 768 上限定义。"""
    token_count = len(response_ids)
    total = max(token_count - 4, 0)
    unique = len({tuple(response_ids[start : start + 5]) for start in range(total)})
    repetition = 1 - unique / total if total else 0.0
    return {
        "hit_token_cap": token_count >= 768,
        "token_rep5": repetition,
        "high_repetition": repetition > 0.5,
    }
