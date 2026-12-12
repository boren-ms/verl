"""One fixed, English-only step-0 reward-scale calibration; no optimizer update."""

import math
import statistics
from typing import Any


def _dispersion(records: list[dict[str, Any]]) -> dict[str, float]:
    result = {}
    for key in ("wer_delta", "ctc_delta"):
        values = [r[key] for r in records]
        center = statistics.median(values)
        result[f"{key}_std"] = statistics.pstdev(values)
        result[f"{key}_scaled_mad"] = 1.4826 * statistics.median(abs(x - center) for x in values)
    return result


def _quantiles(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    result = {}
    for probability in (0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1):
        position = (len(values) - 1) * probability
        low, high = math.floor(position), math.ceil(position)
        result[str(probability)] = values[low] + (values[high] - values[low]) * (position - low)
    return result


def calibrate_kappa(
    records: list[dict[str, Any]],
    *,
    expected_sessions: set[str],
    max_sample_clip_fraction: float = 0.03,
    max_greedy_clip_fraction: float = 0.02,
    acoustic_delta_monitor_fraction: float = 0.35,
) -> dict[str, Any]:
    """Use paired scaled MAD after excluding any clipped sample/baseline."""
    # Callers retain exactly one row per sampled trajectory, not per segment.
    sessions = [r["session"] for r in records]
    if len(sessions) != len(set(sessions)) or set(sessions) != expected_sessions:
        raise ValueError(
            f"Incomplete CTC calibration: expected {len(expected_sessions)} English trajectories, got {len(sessions)}; "
            f"missing={sorted(expected_sessions - set(sessions))}; "
            f"unexpected={sorted(set(sessions) - expected_sessions)}"
        )
    numeric = (r[key] for r in records for key in ("wer_delta", "ctc_delta", "ctc_score", "greedy_ctc_score"))
    if len(records) < 2 or not all(math.isfinite(x) for x in numeric):
        raise ValueError("Calibration requires at least two finite English sampled trajectories")
    greedy = {}
    for record in records:
        parent = record["session"].rsplit("_", 1)[0]
        value = (record["greedy_ctc_score"], record["greedy_ctc_clipped"])
        if parent in greedy and greedy[parent] != value:
            raise ValueError(f"Inconsistent greedy CTC baseline for {parent}")
        greedy[parent] = value
    unclipped = [r for r in records if not r["ctc_clipped"] and not r["greedy_ctc_clipped"]]
    dispersion = (
        _dispersion(unclipped)
        if unclipped
        else dict.fromkeys(("wer_delta_std", "ctc_delta_std", "wer_delta_scaled_mad", "ctc_delta_scaled_mad"))
    )
    wer_std, ctc_std = dispersion["wer_delta_std"], dispersion["ctc_delta_std"]
    wer_scale, ctc_scale = dispersion["wer_delta_scaled_mad"], dispersion["ctc_delta_scaled_mad"]
    sample_clipped = sum(bool(r["ctc_clipped"]) for r in records)
    greedy_clipped = sum(bool(value[1]) for value in greedy.values())
    sample_fraction, greedy_fraction = sample_clipped / len(records), greedy_clipped / len(greedy)
    valid_scale = wer_scale is not None and ctc_scale is not None and wer_scale > 0 and ctc_scale > 0
    kappa_mad = wer_scale / ctc_scale if valid_scale else None
    kappa_std = wer_std / ctc_std if wer_std is not None and ctc_std is not None and ctc_std > 0 else None
    delta_clipped = sum(abs(kappa_mad * r["ctc_delta"]) > 2 * wer_scale for r in records) if valid_scale else None
    delta_fraction = delta_clipped / len(records) if delta_clipped is not None else None
    accepted = (
        sample_fraction <= max_sample_clip_fraction
        and greedy_fraction <= max_greedy_clip_fraction
        and len(unclipped) >= 2
        and valid_scale
    )
    return {
        "accepted": accepted,
        "kappa": kappa_mad if accepted else None,
        "scale_method": "1.4826*MAD_excluding_sample_or_greedy_clipped",
        "kappa_mad": kappa_mad,
        "kappa_std": kappa_std,
        "wer_delta_scale": wer_scale,
        "acoustic_delta_clipped_count": delta_clipped,
        "acoustic_delta_clipped_fraction": delta_fraction,
        "acoustic_delta_monitor_exceeded": delta_fraction is not None
        and delta_fraction > acoustic_delta_monitor_fraction,
        "max_sample_clip_fraction": max_sample_clip_fraction,
        "max_greedy_clip_fraction": max_greedy_clip_fraction,
        "acoustic_delta_monitor_fraction": acoustic_delta_monitor_fraction,
        "wer_delta_std": wer_std,
        "ctc_delta_std": ctc_std,
        "n": len(records),
        "std_n": len(unclipped),
        "std_excluded_n": len(records) - len(unclipped),
        "sample_clipped_count": sample_clipped,
        "sample_clipped_fraction": sample_fraction,
        "greedy_count": len(greedy),
        "greedy_clipped_count": greedy_clipped,
        "greedy_clipped_fraction": greedy_fraction,
        "sample_impossible_segments": sum(r["ctc_impossible_segments"] for r in records),
        "dispersion_all": _dispersion(records),
        "dispersion_unclipped": dispersion,
        "sample_score_quantiles": _quantiles([r["ctc_score"] for r in records]),
        "greedy_score_quantiles": _quantiles([value[0] for value in greedy.values()]),
    }


def run_calibration(trainer: Any, agent_loop_manager: Any) -> dict[str, Any]:
    import json
    import time
    from pathlib import Path

    import transfer_queue as tq

    if trainer.global_steps != 0 or trainer.config.trainer.resume_mode != "disable":
        raise ValueError("CTC calibration requires fresh base weights at step 0 with resume disabled")
    trainer.agent_loop_manager = agent_loop_manager
    start = time.perf_counter()
    options = trainer.config.asr.ctc_judge
    prompts = trainer._next_train_batch()
    expected_sessions = {
        f"{uid}_{sample}"
        for uid, source in zip(list(prompts["uid"]), list(prompts["data_source"]), strict=True)
        if source in options.sources
        for sample in range(trainer.config.actor_rollout_ref.rollout.n)
    }
    if len(expected_sessions) != options.calibration_expected_samples:
        raise ValueError(
            f"CTC step-0 batch changed: expected {options.calibration_expected_samples} English trajectories, "
            f"found {len(expected_sessions)}"
        )
    trainer._submit_batch_to_rollout(prompts)
    batch, _ = trainer.replay_buffer.sample(
        global_steps=0, partition_id="train", batch_size=trainer.config.data.train_batch_size
    )
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
    records, seen = [], set()
    for key, fields in zip(batch.keys, list(data["extra_fields"]), strict=True):
        session = key.rsplit("_", 1)[0]
        info = fields["reward_extra_info"]
        if session in seen or "ctc_delta" not in info:
            continue
        seen.add(session)
        records.append({"session": session, **info})
    root = Path(trainer.config.trainer.default_local_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Persist every row before applying gates, including an incomplete batch.
    (root / "ctc_calibration_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    result = {"step": 0, "rollout_seconds": time.perf_counter() - start, "score_floor": options.score_floor}
    try:
        result.update(
            calibrate_kappa(
                records,
                expected_sessions=expected_sessions,
                max_sample_clip_fraction=options.max_sample_clip_fraction,
                max_greedy_clip_fraction=options.max_greedy_clip_fraction,
                acoustic_delta_monitor_fraction=options.acoustic_delta_monitor_fraction,
            )
        )
    except ValueError as error:
        result.update(accepted=False, kappa=None, n=len(records), error=str(error))
    (root / "ctc_calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print("CTC_STEP0_CALIBRATION=" + json.dumps(result), flush=True)
    trainer._shutdown_dump_executor()
    if not result["accepted"]:
        raise ValueError(
            f"CTC calibration rejected (invalid data or score-floor clipping over configured limits): {result}"
        )
    return result
