"""Whole-parent counterfactual credit with fixed greedy scorer measurements."""

import math
import time


def cf_beta(config):
    """Return the enabled counterfactual weight, or None without changing legacy behavior."""
    asr = config.get("asr") if hasattr(config, "get") else getattr(config, "asr", None)
    options = (asr or {}).get("segment_cf") or {}
    if not options.get("enable", False):
        return None
    if ((asr or {}).get("segment_credit") or {}).get("enable", False):
        raise ValueError(
            "Counterfactual credit and aligner segcredit (asr.segment_credit.enable) are mutually exclusive"
        )
    if options.get("single_segment", False):
        raise ValueError("asr.segment_cf.single_segment=true is unsupported: K=1 must keep its shared reward")
    if (config.get("algorithm") or {}).get("adv_estimator") != "remax":
        raise ValueError("Counterfactual segment credit requires algorithm.adv_estimator=remax")
    beta = float(options.get("beta", 0.5))
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("asr.segment_cf.beta must be a finite non-negative number")
    return beta


def counterfactual_scores(score, sampled, greedy, *, reward=None):
    """Score greedy single-segment replacements against the same whole parent reference."""
    if not isinstance(sampled, list | tuple) or not isinstance(greedy, list | tuple):
        raise ValueError("segcf requires sampled and greedy segment lists")
    if not sampled or len(sampled) != len(greedy):
        raise ValueError("segcf requires equal K>=1 sampled and greedy segment lists")
    if any(not isinstance(text, str) for text in (*sampled, *greedy)):
        raise ValueError("segcf requires string segment responses")
    start = time.perf_counter()
    sampled_reward = float(score(list(sampled))) if reward is None else float(reward)
    greedy_reward = float(score(list(greedy)))
    deltas = [
        float(score(list(greedy[:index]) + [text] + list(greedy[index + 1 :]))) - greedy_reward
        for index, text in enumerate(sampled)
    ]
    gap = sampled_reward - greedy_reward
    return {
        "R": sampled_reward,
        "R_greedy": greedy_reward,
        "gap": gap,
        "d": deltas,
        "sum_d": sum(deltas),
        "interaction": gap - sum(deltas),
        "score_calls": len(sampled) + 1 + (reward is None),
        "seconds": time.perf_counter() - start,
    }
