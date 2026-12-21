"""F2 的训练循环检测与组内奖励替换；此 token-ID 指标不等同离线评测 rep5。"""

from collections import defaultdict
from math import isfinite


def response_loop_metrics(response_ids):
    """逐段检查完整生成 token IDs（含 EOS/header，不使用 loss mask）。

    滑动 5-gram 重复率为 ``1 - unique / total``，不足 5 tokens 时为 0；
    严格大于 0.5 或长度达到 768 即触发。此训练指标不是离线评测 rep5。
    """
    token_count = len(response_ids)
    total = max(token_count - 4, 0)
    unique = len({tuple(response_ids[start : start + 5]) for start in range(total)})
    repetition = 1 - unique / total if total else 0.0
    capped = token_count >= 768
    repeated = repetition > 0.5
    return {
        "token_count": token_count,
        "hit_token_cap": capped,
        "token_rep5": repetition,
        "high_repetition": repeated,
        "triggered": capped or repeated,
    }


def loopguard_rewards(keys, responses, rewards, *, enabled=False, padding=None):
    """将触发采样的最终标量奖励替换为惩罚前、含触发样本的 prompt 组最低分。

    TQ 的 key 为 ``{prompt_uid}_{session_id}_{segment_index}``。多段任一段
    触发则整条采样触发；各段应共享同一个 ASR outcome reward。全组触发时
    全部取原始 min，不使用 greedy baseline，不改 scorer 分项或后续 KL。
    padding 不参与统计/min，但同步对应采样的结果。关闭时原样返回 rewards。
    """
    if not enabled:
        return rewards, {}
    padding = [False] * len(keys) if padding is None else padding
    if not len(keys) == len(responses) == len(rewards) == len(padding):
        raise ValueError("Loopguard requires aligned keys, responses, rewards and padding")
    sessions = defaultdict(list)
    row_sessions = []
    for row_index, key in enumerate(keys):
        prompt_uid, session_id, segment_index = key.rsplit("_", 2)
        int(segment_index)
        session = (prompt_uid, session_id)
        row_sessions.append(session)
        if not padding[row_index]:
            sessions[session].append(row_index)
    groups = defaultdict(list)
    segment_metrics = []
    triggered = {}
    scores = {}
    for session, indices in sessions.items():
        values = [rewards[index] for index in indices]
        if not all(isfinite(value) for value in values):
            raise ValueError("Loopguard requires finite outcome rewards")
        if any(value != values[0] for value in values):
            raise ValueError("Loopguard requires a shared outcome reward across all segments of a sample")
        scores[session] = values[0]
        checks = [response_loop_metrics(responses[index]) for index in indices]
        segment_metrics.extend(checks)
        triggered[session] = any(check["triggered"] for check in checks)
        groups[session[0]].append(session)
    replacements = {}
    all_triggered = 0
    for group in groups.values():
        minimum = min(scores[session] for session in group)
        all_triggered += all(triggered[session] for session in group)
        for session in group:
            if triggered[session]:
                replacements[session] = minimum
    adjusted = rewards
    if replacements:
        adjusted = [replacements.get(session, reward) for session, reward in zip(row_sessions, rewards, strict=True)]
    metrics = {
        "loopguard/groups": len(groups),
        "loopguard/samples": len(sessions),
        "loopguard/penalized_samples": sum(triggered.values()),
        "loopguard/all_triggered_groups": all_triggered,
        "loopguard/capped_segments": sum(check["hit_token_cap"] for check in segment_metrics),
        "loopguard/repeated_segments": sum(check["high_repetition"] for check in segment_metrics),
        "loopguard/token_rep5_mean": (
            sum(check["token_rep5"] for check in segment_metrics) / len(segment_metrics) if segment_metrics else 0.0
        ),
    }
    return adjusted, metrics
