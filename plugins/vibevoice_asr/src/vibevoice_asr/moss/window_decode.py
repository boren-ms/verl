"""Windowed MOSS-Transcribe-Diarize decoding with vLLM: M1 (independent windows) or M3 (speaker memory).

Same windows as ``moss.decode`` (non-overlapping ``--window-seconds``), same
official prompt text (``inference_utils.build_transcription_messages`` rendered
by the model's chat template) and the same official 16 kHz loader. The audio
is handed to vLLM as a waveform; the vLLM MOSS processor builds the Whisper
features, the 4x-merged audio span and the 2-second time markers exactly like
the HF processor (the prompt length is recorded per window to check that).

All windows at the same position of all sessions in the shard are generated in
one ``LLM.generate`` call (greedy, ``temperature=0``). In M3 mode each
session's next input depends on its previous outputs (``memory.SessionMemory``).

Output ``details.raw.jsonl`` rows are compatible with ``moss.convert`` /
``moss.speaker_link`` (M1 -> M1/M2 scoring); M3 rows carry the extra per-window
memory fields (M3b: also the CAM++ fallback records) and are converted by
``moss.convert`` through ``memory.replay``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

from .format import window_plan
from .loop_guard import GuardConfig, guard_windows
from .memory import MemoryConfig, SessionMemory
from .prefix_control import CONTROL_MODES, ControlSession
from .speaker_count_prompt import add_speaker_count, window_count


class VllmBackend:
    def __init__(self, model_path, *, max_model_len, gpu_memory_utilization, max_new_tokens, seed):
        import vllm_moss_td

        vllm_moss_td.register()
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"audio": 1},
            seed=seed,
        )
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.SamplingParams = SamplingParams

    def generate(self, prompt_text, audios, sr):
        prompts = [prompt_text] * len(audios) if isinstance(prompt_text, str) else prompt_text
        reqs = [
            {"prompt": prompt, "multi_modal_data": {"audio": (a, sr)}}
            for prompt, a in zip(prompts, audios, strict=True)
        ]
        params = self.SamplingParams(temperature=0.0, max_tokens=self.max_new_tokens, skip_special_tokens=True)
        outs = self.llm.generate(reqs, params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            res.append(
                {
                    "raw": c.text.strip(),
                    "prompt_len": len(o.prompt_token_ids),
                    "generated_tokens": len(c.token_ids),
                    "finish_reason": c.finish_reason,
                }
            )
        return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["m1", "m3", "m3b", *CONTROL_MODES], required=True)
    p.add_argument("--prefix-plan", type=Path, help="P3-E0d control plan (prefix_control; m3b-silence/m3b-foreign)")
    p.add_argument("--campplus", help="CAM++ checkpoint (M3b fallback; same model/features as M2 speaker_link)")
    p.add_argument("--window-seconds", type=float, default=90.0)
    p.add_argument("--min-tail-seconds", type=float, default=0.0)
    p.add_argument("--window-offset-seconds", type=float, choices=(0, 200, 400), default=0)
    p.add_argument("--loop-guard", action="store_true", help="用冻结循环保护重新解码退化窗")
    p.add_argument("--speaker-counts", type=Path, help="D3 JSON: session id -> actual-window counts")
    p.add_argument("--speaker-count-offset", type=int, choices=(-1, 0, 1), default=0)
    p.add_argument("--max-new-tokens", type=int, default=65536)
    p.add_argument("--max-model-len", type=int, default=69632)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only the first N sessions (smoke tests)")
    args = p.parse_args(argv)
    if args.speaker_counts and args.mode != "m1":
        p.error("D3 speaker counts require independent M1 windows before M2 linking")
    if args.speaker_count_offset and not args.speaker_counts:
        p.error("Count offset requires --speaker-counts")
    if (args.loop_guard or args.window_offset_seconds) and args.mode != "m1":
        p.error("E2 offset and loop guard require independent windows")

    import moss_transcribe_diarize.inference_utils as iu
    import torch
    from transformers import AutoProcessor

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "details.raw.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    rows = [r for r in rows if r["id"] not in done]

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, fix_mistral_regex=True)
    sr = processor.feature_extractor.sampling_rate
    official_messages = iu.build_transcription_messages("window")
    prompt_text = processor.apply_chat_template(official_messages, tokenize=False, add_generation_prompt=True)
    count_plans = json.loads(args.speaker_counts.read_text()) if args.speaker_counts else None
    t_load = time.monotonic()
    backend = VllmBackend(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    import vllm

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "backend": "vllm",
        "vllm": vllm.__version__,
        "model_load_s": round(time.monotonic() - t_load, 1),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "moss_td_max_audio_s": os.environ.get("MOSS_TD_MAX_AUDIO_S"),
        "sampling_rate": sr,
        "prompt": iu.DEFAULT_PROMPT,
        "prompt_text": prompt_text,
    }

    memory_config = MemoryConfig.m3b() if args.mode == "m3b" else MemoryConfig.m3()
    embed = None
    if args.mode == "m3b":
        from .speaker_link import SR as CAMPP_SR
        from .speaker_link import CamPP

        if sr != CAMPP_SR:
            raise ValueError(f"CAM++ expects {CAMPP_SR} Hz audio, got {sr}")
        embed = CamPP(args.campplus, "cuda").embed
    control_plan = None
    if args.mode in CONTROL_MODES:
        if args.prefix_plan is None:
            raise ValueError(f"--mode {args.mode} needs --prefix-plan")
        control_plan = json.loads(args.prefix_plan.read_text())["sessions"]
        memory_config = None
    donor_cache = {}

    def load_donor(path):
        if path not in donor_cache:
            donor_cache[path] = iu.load_audio_item(path, sampling_rate=sr)
        return donor_cache[path]

    config["memory_config"] = dataclasses.asdict(memory_config) if args.mode not in ("m1", *CONTROL_MODES) else None
    (args.output_dir / f"config.{os.getpid()}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    sessions = {}
    for row in rows:
        wav = iu.load_audio_item(row["audio_path"], sampling_rate=sr)
        duration = len(wav) / sr
        sessions[row["id"]] = {
            "row": row,
            "duration": duration,
            "mem": ControlSession(
                wav,
                sr,
                window_plan(duration, args.window_seconds, args.min_tail_seconds, args.window_offset_seconds),
                control_plan[row["id"]],
                args.mode,
                load_donor,
            )
            if control_plan is not None
            else SessionMemory(
                wav,
                sr,
                window_plan(duration, args.window_seconds, args.min_tail_seconds, args.window_offset_seconds),
                use_memory=args.mode != "m1",
                config=memory_config,
                embed=embed,
            ),
            "wav": wav,
            "t0": time.monotonic(),
            "gen_s": 0.0,
        }
    stats = {"steps": 0, "requests": 0, "generated_tokens": 0, "input_audio_s": 0.0, "wall_s": 0.0}
    with out_path.open("a") as out:
        while True:
            active = [sid for sid, s in sessions.items() if not s["mem"].done()]
            if not active:
                break
            inputs = [sessions[sid]["mem"].next_input() for sid in active]
            prompts, count_audit = [], []
            for sid in active:
                memory = sessions[sid]["mem"]
                audit = {}
                prompt = prompt_text
                if count_plans is not None:
                    offset, length = memory.plan[memory.index]
                    count = window_count(count_plans[sid], memory.index, offset, length)
                    supplied = count + args.speaker_count_offset
                    if supplied < 1:
                        raise ValueError("K=1 has no minus-one control; exclude these sessions before decoding")
                    prompt = processor.apply_chat_template(
                        add_speaker_count(official_messages, supplied), tokenize=False, add_generation_prompt=True
                    )
                    audit = {"reference_speakers": count, "prompt_speakers": supplied, "actual_prompt_text": prompt}
                prompts.append(prompt)
                count_audit.append(audit)
            t1 = time.monotonic()
            results = backend.generate(prompts, inputs, sr)
            elapsed = time.monotonic() - t1
            total_tok = sum(r["generated_tokens"] for r in results) or 1
            stats["steps"] += 1
            stats["requests"] += len(active)
            stats["generated_tokens"] += total_tok
            stats["input_audio_s"] += sum(len(a) for a in inputs) / sr
            stats["wall_s"] += elapsed
            for sid, audio, res, audit in zip(active, inputs, results, count_audit, strict=True):
                s = sessions[sid]
                share = elapsed * res["generated_tokens"] / total_tok
                s["gen_s"] += share
                s["mem"].consume(
                    res["raw"],
                    prompt_len=res["prompt_len"],
                    generated_tokens=res["generated_tokens"],
                    truncated=res["generated_tokens"] >= args.max_new_tokens,
                    finish_reason=res["finish_reason"],
                    input_s=round(len(audio) / sr, 3),
                    step_elapsed_s=round(elapsed, 2),
                    step_batch=len(active),
                    elapsed_s=round(share, 3),
                    **audit,
                )
                if s["mem"].done():
                    windows = s["mem"].windows
                    guard_record = None
                    if args.loop_guard:
                        windows, guard_record = guard_windows(
                            windows,
                            s["wav"],
                            sr,
                            backend.generate,
                            prompt_text=prompt_text,
                            max_new_tokens=args.max_new_tokens,
                            config=GuardConfig(),
                        )
                        s["gen_s"] += guard_record["generate_s"]
                    s["wav"] = None
                    detail = {
                        "id": sid,
                        "audio_path": s["row"]["audio_path"],
                        "duration": round(s["duration"], 3),
                        "window_seconds": args.window_seconds,
                        "min_tail_seconds": args.min_tail_seconds,
                        "mode": args.mode,
                        "memory_config": config["memory_config"],
                        "seed": args.seed,
                        "window_offset_seconds": args.window_offset_seconds,
                        "windows": windows,
                        **({"loop_guard": guard_record} if guard_record is not None else {}),
                        "elapsed_s": round(time.monotonic() - s["t0"], 2),
                        "generate_s": round(s["gen_s"], 2),
                    }
                    out.write(json.dumps(detail, ensure_ascii=False) + "\n")
                    out.flush()
                    print(
                        "DONE",
                        sid,
                        len(s["mem"].windows),
                        sum(w["generated_tokens"] for w in s["mem"].windows),
                        flush=True,
                    )
            print("STEP", stats["steps"], len(active), total_tok, round(elapsed, 1), flush=True)
    (args.output_dir / f"throughput.{os.getpid()}.json").write_text(
        json.dumps(
            {
                **stats,
                "tok_per_s": stats["generated_tokens"] / max(stats["wall_s"], 1e-9),
                "rtf_input": stats["wall_s"] / max(stats["input_audio_s"], 1e-9),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
