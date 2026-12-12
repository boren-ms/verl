"""Frozen, node-local acoustic judge, sharing GPU0 with policy rollout.

Each parent stays pinned in the actor cache until its greedy and sampled
trajectories settle. No LRU eviction may cause a second forward for that parent.
"""

import json
import math
import time
from typing import Any

import torch

from recipe.phimm.agentic.ctc_text import spoken_ctc_text
from recipe.phimm.reward.asr_response import get_hyp_text


def judge_enabled(config: Any, row: dict[str, Any] | None = None) -> bool:
    asr = config.get("asr", {}) if hasattr(config, "get") else getattr(config, "asr", {})
    options = asr.get("ctc_judge", {})
    if not options.get("enabled", False) or options.get("mu", 0) == 0:
        return False
    return row is None or row["data_source"] in options["sources"]


def select_node_judge(actors: dict[str, Any], node_id: str) -> Any:
    """Use the local judge, or route CPU-only helper workers to a GPU node."""
    if not actors:
        raise ValueError("No GPU-node CTC judges are available")
    return actors[node_id] if node_id in actors else actors[min(actors)]


def add_acoustic_reward(
    result: dict[str, Any],
    acoustic_score: float,
    *,
    mu: float,
    kappa: float | None,
    wer_delta_scale: float | None = None,
    calibration_only: bool = False,
    greedy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Do not even reconstruct the result when disabled: exact baseline behavior.
    if mu == 0:
        return result
    if not calibration_only:
        if kappa is None or not math.isfinite(kappa) or kappa <= 0:
            raise ValueError("CTC kappa must be calibrated at step 0 and fixed to a finite positive value")
        if wer_delta_scale is None or not math.isfinite(wer_delta_scale) or wer_delta_scale <= 0:
            raise ValueError("CTC WER-delta scale must be calibrated at step 0 and fixed to a finite positive value")
    if not math.isfinite(acoustic_score):
        raise ValueError("Non-finite CTC acoustic score")
    # Greedy remains the raw WER baseline. Calibration only collects deltas;
    # it cannot mix a reward before its fixed scales are known.
    mixed = {**result, "wer_reward": result["score"], "ctc_score": acoustic_score, "ctc_reward": 0.0}
    if greedy is not None:
        mixed.update(
            greedy_wer_reward=greedy["wer_reward"],
            greedy_ctc_score=greedy["ctc_score"],
            greedy_ctc_reward=greedy["ctc_reward"],
            greedy_ctc_clipped=greedy.get("ctc_clipped", 0),
            greedy_ctc_clipped_segments=greedy.get("ctc_clipped_segments", 0),
            greedy_ctc_impossible_segments=greedy.get("ctc_impossible_segments", 0),
            greedy_ctc_judge_seconds=greedy.get("ctc_judge_seconds", 0.0),
            wer_delta=result["score"] - greedy["wer_reward"],
            ctc_delta=acoustic_score - greedy["ctc_score"],
        )
        if not calibration_only:
            scaled_delta = kappa * mixed["ctc_delta"]
            bound = 2 * wer_delta_scale
            clipped_delta = min(max(scaled_delta, -bound), bound)
            mixed.update(
                ctc_scaled_delta=scaled_delta,
                ctc_delta_clipped=int(abs(scaled_delta) > bound),
                ctc_reward=mu * clipped_delta,
            )
            mixed["score"] += mixed["ctc_reward"]
        mixed["d_score"] = mixed["score"] - greedy["score"]
    return mixed


class FrozenCTCJudge:
    """One synchronous actor serializes GPU calls and owns all parent caches."""

    def __init__(
        self, model_path: str, max_audio_dur: float | None = None, version: int = 2609, score_floor: float = -50.0
    ) -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        from recipe.phimm.utils.audio import load_audio
        from verl.utils.fs import copy_to_local

        torch.set_num_threads(4)
        if not math.isfinite(score_floor) or score_floor >= 0:
            raise ValueError("CTC score floor must be finite and negative")
        self.score_floor = score_floor
        model_path = copy_to_local(model_path)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_path, torch_dtype=torch.float16).cuda().eval()
        self.model.requires_grad_(False)
        self.load_audio = load_audio
        self.max_audio_dur, self.version = max_audio_dur, version
        self.parents = {}
        self.forward_count = 0

    def ready(self) -> dict[str, Any]:
        return {
            "device": torch.cuda.get_device_name(),
            "frozen": not any(p.requires_grad for p in self.model.parameters()),
        }

    @torch.inference_mode()
    def _encode(self, rows: list[dict[str, Any]]) -> list[tuple[torch.Tensor, float, bool]]:
        frames = []
        for row in rows:
            audio, sr = self.load_audio(row, self.max_audio_dur)
            if sr != 16000:
                raise ValueError(f"CTC judge requires 16kHz audio, got {sr}")
            inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
            logits = self.model(inputs.input_values.to(device="cuda", dtype=torch.float16)).logits
            frames.append(
                (
                    logits.float().log_softmax(-1).transpose(0, 1).contiguous(),
                    len(audio) / sr,
                    bool(torch.isfinite(logits).all()),
                )
            )
            self.forward_count += 1
        return frames

    @torch.inference_mode()
    def score(self, uid: str, rows: list[dict[str, Any]], texts: list[str]) -> dict[str, float]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache_hit = uid in self.parents
        if not cache_hit:
            self.parents[uid] = self._encode(rows)
        frames = self.parents[uid]
        if len(frames) != len(texts):
            raise ValueError("CTC judge requires one hypothesis per audio segment")
        scores, durations = [], []
        clipped_segments = impossible_segments = 0
        for segment_index, ((logp, duration, logits_finite), text) in enumerate(zip(frames, texts, strict=True)):
            text = spoken_ctc_text(get_hyp_text(text, version=self.version))
            target = torch.tensor(
                self.processor.tokenizer(text, add_special_tokens=False).input_ids, dtype=torch.long, device="cuda"
            )
            repeated_tokens = int((target[1:] == target[:-1]).sum())
            impossible = target.numel() + repeated_tokens > logp.shape[0]
            # An impossible target has no CTC path. Retain the trajectory at
            # the same lower bound used for finite scores, never at zero loss.
            loss = None
            score = self.score_floor
            if not impossible:
                loss = torch.nn.functional.ctc_loss(
                    logp,
                    target,
                    torch.tensor([logp.shape[0]], dtype=torch.long),
                    torch.tensor([target.numel()], dtype=torch.long),
                    blank=self.model.config.pad_token_id,
                    reduction="sum",
                    zero_infinity=False,
                )
                score = -float(loss) / max(target.numel(), 5)
            log_probs_finite = bool(torch.isfinite(logp).all())
            if not logits_finite or not log_probs_finite or not math.isfinite(score):
                diagnostic = {
                    "parent": uid,
                    "segment_index": segment_index,
                    "audio_seconds": duration,
                    "ctc_frames": logp.shape[0],
                    "target_tokens": target.numel(),
                    "adjacent_repeat_count": repeated_tokens,
                    "min_required_frames": target.numel() + repeated_tokens,
                    "impossible_alignment": impossible,
                    "logits_finite": logits_finite,
                    "log_probs_finite": log_probs_finite,
                    "ctc_loss": str(float(loss)) if loss is not None else None,
                }
                raise ValueError("CTC_NONFINITE_DIAGNOSTIC=" + json.dumps(diagnostic, sort_keys=True))
            clipped_segments += int(impossible or score < self.score_floor)
            impossible_segments += int(impossible)
            scores.append(max(score, self.score_floor))
            durations.append(duration)
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return {
            "ctc_score": sum(s * d for s, d in zip(scores, durations, strict=True)) / sum(durations),
            "ctc_clipped": int(clipped_segments > 0),
            "ctc_clipped_segments": clipped_segments,
            "ctc_impossible_segments": impossible_segments,
            "ctc_score_floor": self.score_floor,
            "ctc_judge_seconds": time.perf_counter() - start,
            "ctc_forward_cache_hit": int(cache_hit),
            "ctc_gpu_used_mib": (total - free) / 2**20,
            "ctc_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }

    def release(self, uid: str) -> None:
        self.parents.pop(uid, None)


def create_node_judges(config: Any) -> dict[str, Any]:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    options = config.asr.ctc_judge
    if not options.get("calibration_only", False):
        add_acoustic_reward(
            {"score": 0.0}, 0.0, mu=options.mu, kappa=options.kappa, wer_delta_scale=options.wer_delta_scale
        )
    actors = {}
    for node in ray.nodes():
        if node["Alive"] and node["Resources"].get("GPU", 0) > 0:
            actors[node["NodeID"]] = (
                ray.remote(FrozenCTCJudge)
                .options(
                    num_cpus=4,
                    num_gpus=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                    runtime_env={"env_vars": {"RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0", "CUDA_VISIBLE_DEVICES": "0"}},
                )
                .remote(options.model_path, config.data.max_audio_dur, config.data.version, options.score_floor)
            )
    if len(actors) != config.trainer.nnodes:
        raise ValueError(f"Expected {config.trainer.nnodes} GPU nodes for CTC judge, got {len(actors)}")
    return actors
