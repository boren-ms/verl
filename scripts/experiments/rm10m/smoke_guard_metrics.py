# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bo Ren

"""独立CPU guard按真实训练步执行放大组阈值，不修改训练计算。"""

import math
import re

NUMBER = r"-?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def parse_metric_lines(tail):
    clean = re.sub(r"\x1b\[[0-9;]*m", "", tail)
    rows = {}
    for line in clean.splitlines():
        match = re.search(r"step:(\d+) - (.*)", line)
        if match:
            rows[int(match[1])] = {
                key: float(value) for key, value in re.findall(r"([\w@/.,-]+):\s*(" + NUMBER + ")", match[2], re.I)
            }
    return rows


def check_smoke_metrics(rows, state, *, amplified):
    """每步至多计数一次；缺步不推断连续，只有放大组启用额外阈值。"""
    reason = None
    for step, metrics in sorted(rows.items()):
        previous = state.get("last_metric_step", 0)
        if step <= previous:
            continue
        if any(not math.isfinite(value) for value in metrics.values()):
            reason = reason or "nonfinite_training_metric"
        if amplified:
            if step != previous + 1:
                state["high_grad_steps"] = 0
            high = metrics.get("actor/grad_norm", 0) > 1.0
            state["high_grad_steps"] = state.get("high_grad_steps", 0) + 1 if high else 0
            if state["high_grad_steps"] >= 2:
                reason = reason or "duration_scaled_grad_norm_above_1_two_steps"
            if metrics.get("actor/kl_loss", 0) > 1.0:
                reason = reason or "duration_scaled_kl_loss_above_1"
            if metrics.get("actor/ppo_kl", 0) > 0.05:
                reason = reason or "duration_scaled_ppo_kl_above_0_05"
        state["last_metric_step"] = step
    return reason
