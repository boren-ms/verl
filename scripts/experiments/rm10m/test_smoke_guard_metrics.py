# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bo Ren

"""核验放大组护栏的连续步语义，避免重复轮询或正常梯度误停。"""

from smoke_guard_metrics import check_smoke_metrics, parse_metric_lines


def test_normal_gradient_and_single_spike_do_not_stop():
    state = {}
    assert check_smoke_metrics({1: {"actor/grad_norm": 0.5}}, state, amplified=True) is None
    assert check_smoke_metrics({2: {"actor/grad_norm": 1.1}}, state, amplified=True) is None
    assert check_smoke_metrics({2: {"actor/grad_norm": 1.1}}, state, amplified=True) is None
    assert state["high_grad_steps"] == 1
    assert "two_steps" in check_smoke_metrics({3: {"actor/grad_norm": 1.2}}, state, amplified=True)


def test_missing_step_does_not_count_as_consecutive():
    assert check_smoke_metrics({1: {"actor/grad_norm": 2}, 3: {"actor/grad_norm": 2}}, {}, amplified=True) is None


def test_plain_group_does_not_use_amplified_thresholds():
    rows = {1: {"actor/grad_norm": 2, "actor/kl_loss": 2, "actor/ppo_kl": 0.1}, 2: {"actor/grad_norm": 2}}
    assert check_smoke_metrics(rows, {}, amplified=False) is None


def test_exact_thresholds_are_allowed():
    assert check_smoke_metrics({1: {"actor/kl_loss": 1, "actor/ppo_kl": 0.05}}, {}, amplified=True) is None
    assert "kl_loss" in check_smoke_metrics({1: {"actor/kl_loss": 1.01}}, {}, amplified=True)
    assert "ppo_kl" in check_smoke_metrics({1: {"actor/ppo_kl": 0.051}}, {}, amplified=True)


def test_nan_and_inf_stop_all_groups():
    for value in (float("nan"), float("inf")):
        for amplified in (False, True):
            assert check_smoke_metrics({1: {"actor/grad_norm": value}}, {}, amplified=amplified) == (
                "nonfinite_training_metric"
            )


def test_real_log_parser_preserves_step_and_metrics():
    rows = parse_metric_lines(
        "\x1b[32mstep:2 - actor/grad_norm:1.2 - actor/ppo_kl:0.01\x1b[0m\nstep:3 - actor/grad_norm:nan"
    )
    assert rows[2] == {"actor/grad_norm": 1.2, "actor/ppo_kl": 0.01}
    assert check_smoke_metrics(rows, {}, amplified=True) == "nonfinite_training_metric"
