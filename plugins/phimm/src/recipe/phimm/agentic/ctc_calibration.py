"""One fixed, English-only step-0 reward-scale calibration; no optimizer update."""

import math
import statistics
from typing import Any


def calibrate_kappa(records: list[dict[str, Any]]) -> dict[str, float | int]:
    # Callers retain exactly one row per sampled trajectory, not per segment.
    wer = [r["wer_delta"] for r in records]
    ctc = [r["ctc_delta"] for r in records]
    if len(wer) < 2 or not all(math.isfinite(x) for x in wer + ctc):
        raise ValueError("Calibration requires at least two finite English sampled trajectories")
    wer_std, ctc_std = statistics.pstdev(wer), statistics.pstdev(ctc)
    if wer_std <= 0 or ctc_std <= 0:
        raise ValueError("Cannot calibrate kappa from a zero-variance reward component")
    return {"kappa": wer_std / ctc_std, "wer_delta_std": wer_std, "ctc_delta_std": ctc_std, "n": len(wer)}


def run_calibration(trainer: Any, agent_loop_manager: Any) -> dict[str, float | int]:
    import json
    import time
    from pathlib import Path

    import transfer_queue as tq

    if trainer.global_steps != 0 or trainer.config.trainer.resume_mode != "disable":
        raise ValueError("CTC calibration requires fresh base weights at step 0 with resume disabled")
    trainer.agent_loop_manager = agent_loop_manager
    start = time.perf_counter()
    trainer._submit_batch_to_rollout(trainer._next_train_batch())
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
    result = {"step": 0, "rollout_seconds": time.perf_counter() - start, **calibrate_kappa(records)}
    root = Path(trainer.config.trainer.default_local_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "ctc_calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "ctc_calibration_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print("CTC_STEP0_CALIBRATION=" + json.dumps(result), flush=True)
    trainer._shutdown_dump_executor()
    return result
