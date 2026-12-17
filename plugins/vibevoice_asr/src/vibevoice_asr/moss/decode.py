"""Greedy MOSS-Transcribe-Diarize decoding, whole-session (M0) or fixed windows (M1/M2).

Every generation goes through the official ``moss_transcribe_diarize.inference_utils``
code path at OpenMOSS/MOSS-Transcribe-Diarize @ 79c675f (``generate_transcription``:
default prompt, chat template, Whisper features, ``model.generate`` with
``do_sample=False``). The only adaptation is that audio is loaded once per
session with the official loader (``load_audio_item``, 16 kHz) and each
window's array slice is handed to the official ``process_audio_info`` hook.

Output: ``details.raw.jsonl`` with one row per session, appended and flushed
after each session (rerunning the same command resumes). Each row keeps every
window's raw text, token counts and wall time. Conversion to the scorer format
is done separately by ``vibevoice_asr.moss.convert``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .format import window_plan


def load_model(model_path, attention):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype="auto", attn_implementation=attention
    )
    model = model.to(dtype=torch.bfloat16).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, fix_mistral_regex=True)
    return model, processor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--window-seconds", type=float, default=0.0, help="0 = whole session in one pass (M0)")
    p.add_argument("--max-new-tokens", type=int, default=65536)
    p.add_argument("--max-length", type=int, default=131072)
    p.add_argument("--attention", default="flash_attention_2")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import torch
    import moss_transcribe_diarize.inference_utils as iu

    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "details.raw.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    t_load = time.monotonic()
    model, processor = load_model(args.model, args.attention)
    sr = processor.feature_extractor.sampling_rate
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_load_s": round(time.monotonic() - t_load, 1),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sampling_rate": sr,
        "prompt": iu.DEFAULT_PROMPT,
    }
    (args.output_dir / f"config.{os.getpid()}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    current = {}
    iu.process_audio_info = lambda messages, sampling_rate: [current["audio"]]
    with out_path.open("a") as out:
        for row in rows:
            if row["id"] in done:
                continue
            t0 = time.monotonic()
            audio = iu.load_audio_item(row["audio_path"], sampling_rate=sr)
            duration = len(audio) / sr
            plan = window_plan(duration, args.window_seconds) if args.window_seconds > 0 else [(0.0, duration)]
            windows = []
            for index, (offset, length) in enumerate(plan):
                current["audio"] = audio[int(round(offset * sr)) : int(round((offset + length) * sr))]
                t1 = time.monotonic()
                result = iu.generate_transcription(
                    model,
                    processor,
                    iu.build_transcription_messages(f"{row['id']}#w{index}"),
                    max_length=args.max_length,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    device=torch.device("cuda"),
                    dtype=torch.bfloat16,
                )
                torch.cuda.synchronize()
                windows.append(
                    {
                        "index": index,
                        "offset": offset,
                        "length": round(len(current["audio"]) / sr, 3),
                        "raw": result["text"],
                        "prompt_len": result["prompt_len"],
                        "generated_tokens": result["generated_tokens"],
                        "truncated": result["generated_tokens"] >= args.max_new_tokens,
                        "elapsed_s": round(time.monotonic() - t1, 2),
                    }
                )
            detail = {
                "id": row["id"],
                "audio_path": row["audio_path"],
                "duration": round(duration, 3),
                "window_seconds": args.window_seconds,
                "seed": args.seed,
                "windows": windows,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "generate_s": round(sum(w["elapsed_s"] for w in windows), 2),
            }
            out.write(json.dumps(detail, ensure_ascii=False) + "\n")
            out.flush()
            print("DONE", row["id"], len(windows), sum(w["generated_tokens"] for w in windows), detail["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
