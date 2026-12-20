"""保留生产 GSPO forward 的逐回复证据，不重分词或混淆两类 ratio。"""


def detailed_response_record(
    response_ids, mask, current, old, rollout, advantages, tis_weights, *, clip_low, clip_high, tis_cap
):
    """使用实际 loss forward 的 detached logprob 复现 GSPO 分支判定。"""
    tensors = [mask, current, old, rollout, advantages, tis_weights]
    if any(tensor.numel() != response_ids.numel() for tensor in tensors):
        raise ValueError("Detailed rollout fields must align with original response token IDs")
    mask, current, old, rollout, advantages, tis_weights = [tensor.detach().float().cpu() for tensor in tensors]
    active = mask.bool()
    seq_log_ratio = ((current - old) * mask).sum() / mask.sum().clamp(min=1)
    ratio = seq_log_ratio.clamp(max=10).exp()
    unclipped_loss = -advantages * ratio
    clipped_loss = -advantages * ratio.clamp(1 - clip_low, 1 + clip_high)
    clipped_branch = (clipped_loss > unclipped_loss) & active
    old_rollout_log_ratio = old - rollout
    raw_tis = old_rollout_log_ratio.clamp(-20, 20).exp()
    return {
        "schema_version": 1,
        "response_token_ids": response_ids.detach().cpu().tolist(),
        "response_mask": mask.tolist(),
        "current_log_probs": current.tolist(),
        "old_log_probs": old.tolist(),
        "rollout_log_probs": rollout.tolist(),
        "advantages": advantages.tolist(),
        "current_old_seq_log_ratio": seq_log_ratio.item(),
        "current_old_seq_ratio": ratio.item(),
        "outside_clip_window": bool(ratio < 1 - clip_low or ratio > 1 + clip_high),
        "clipped_branch": bool(clipped_branch.any()),
        "clipped_branch_token_mask": clipped_branch.tolist(),
        "old_rollout_log_ratio": old_rollout_log_ratio.tolist(),
        "old_rollout_ratio_safety_clamped": raw_tis.tolist(),
        "tis_weights": tis_weights.tolist(),
        "tis_truncated_token_mask": ((raw_tis > tis_cap) & active).tolist(),
        "trainable_tokens": int(active.sum()),
        "clip_low": clip_low,
        "clip_high": clip_high,
        "tis_cap": tis_cap,
    }
