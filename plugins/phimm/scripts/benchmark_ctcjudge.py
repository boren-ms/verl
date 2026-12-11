"""Measure frozen CTC judge compute and Ray RPC cost, without policy training.

Synthetic waveforms isolate compute cost; these measurements do not establish
co-resident policy memory headroom or real training step overhead.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import ray
import torch
from transformers import Wav2Vec2ForCTC


class JudgeProbe:
    def __init__(self, model: str) -> None:
        torch.set_num_threads(4)
        self.model = Wav2Vec2ForCTC.from_pretrained(model, torch_dtype=torch.float16).cuda().eval()
        self.model.requires_grad_(False)
        self.blank = self.model.config.pad_token_id

    @torch.inference_mode()
    def score(self, audio: np.ndarray, candidates: int = 9) -> dict[str, Any]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = torch.as_tensor(audio, device="cuda", dtype=torch.float16)
        # Match wav2vec2 feature-extractor normalization on each waveform.
        x = (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True, unbiased=False) + 1e-7).sqrt()
        logits = self.model(x).logits
        logp = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
        torch.cuda.synchronize()
        forward_s = time.perf_counter() - start
        batch = x.shape[0]
        target_length = max(5, int(x.shape[-1] / 16000 * 10))
        # Alternate nonblank labels: no accidental repeated-label CTC invalidity.
        labels = [i for i in range(logp.shape[-1]) if i != self.blank][:2]
        target = torch.tensor([labels[i % 2] for i in range(target_length)], device="cuda").repeat(batch)
        lengths = torch.full((batch,), logp.shape[0], dtype=torch.long)
        target_lengths = torch.full((batch,), target_length, dtype=torch.long)
        scores = []
        for _ in range(candidates):
            loss = torch.nn.functional.ctc_loss(
                logp, target, lengths, target_lengths, blank=self.blank, reduction="none", zero_infinity=False
            )
            scores.append((-loss / max(target_length, 5)).cpu().tolist())
        torch.cuda.synchronize()
        return {
            "forward_s": forward_s,
            "compute_s": time.perf_counter() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "scores_finite": bool(np.isfinite(scores).all()),
            "gpu": torch.cuda.get_device_name(),
        }


def measure(call: Callable[[np.ndarray], dict[str, Any]], seconds: float, batch: int, repeats: int) -> dict[str, Any]:
    audio = np.random.default_rng(42).normal(0, 0.1, (batch, int(seconds * 16000))).astype(np.float32)
    for _ in range(3):
        call(audio)
    rows = []
    for _ in range(repeats):
        start = time.perf_counter()
        row = call(audio)
        row["wall_s"] = time.perf_counter() - start
        rows.append(row)
    return {
        "seconds": seconds,
        "batch": batch,
        "repeats": repeats,
        "wall_median_s": float(np.median([r["wall_s"] for r in rows])),
        "wall_p95_s": float(np.percentile([r["wall_s"] for r in rows], 95)),
        "forward_median_s": float(np.median([r["forward_s"] for r in rows])),
        "compute_median_s": float(np.median([r["compute_s"] for r in rows])),
        "audio_seconds_per_wall_second": float(batch * seconds / np.median([r["wall_s"] for r in rows])),
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rows),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rows),
        "scores_finite": all(r["scores_finite"] for r in rows),
        "gpu": rows[0]["gpu"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/wav2vec2-large-960h-lv60-self")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    result = {"model": args.model, "candidates_per_forward": 9, "synthetic_audio": True, "measurements": []}
    probe = JudgeProbe(args.model)
    for batch in (1, 4):
        for seconds in (10, 20, 30):
            torch.cuda.reset_peak_memory_stats()
            row = {"mode": "in_process", **measure(probe.score, seconds, batch, args.repeats)}
            result["measurements"].append(row)
            print(json.dumps(row), flush=True)
    del probe
    gc.collect()
    torch.cuda.empty_cache()
    ray.init(address="auto")
    actor = ray.remote(num_gpus=1, num_cpus=4)(JudgeProbe).remote(args.model)
    for batch in (1, 4):
        for seconds in (10, 20, 30):
            row = {
                "mode": "ray_actor",
                **measure(lambda a: ray.get(actor.score.remote(a)), seconds, batch, args.repeats),
            }
            result["measurements"].append(row)
            print(json.dumps(row), flush=True)
    ray.kill(actor)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
