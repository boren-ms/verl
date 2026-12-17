"""HF throughput and memory probe for the loop-transformer P0 (one GPU, batch 1).

Every model decodes the same first ``--count`` segments of a manifest, greedy, with a
fixed 128 new tokens per segment (``min_new_tokens = max_new_tokens``), after one
warm-up segment. Reports weight memory right after loading, the peak allocation,
tokens/s and the per-segment latency. Loop checkpoints run as a real loop (shared
layers + per-depth deltas), not materialized.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import torch

from recipe.phimm.data.prompts import get_task_prompt
from recipe.phimm.utils.audio import load_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local checkpoint directory")
    parser.add_argument("--name", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(2)
    runtime = Path(torch.__file__).resolve().parents[1] / "nvidia/cu13/lib/libcudart.so.13"
    if runtime.is_file():
        os.environ.setdefault("VLLM_CUDART_SO_PATH", str(runtime))
    import hf_qwen35_audio
    from transformers import AutoModelForCausalLM, AutoProcessor

    hf_qwen35_audio.register_hf_audio_model()
    with bf.BlobFile(args.manifest) as stream:
        rows = [json.loads(line) for line in stream][: args.count + 1]
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=False)
    prompt = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": get_task_prompt(style="verb", language="English", lang_hint=True)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    torch.cuda.reset_peak_memory_stats()
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=False, dtype=torch.bfloat16).cuda().eval()
    )
    torch.cuda.synchronize()
    weights_bytes = torch.cuda.memory_allocated()
    receipt = {
        "name": args.name,
        "model": args.model,
        "time_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "params": sum(p.numel() for p in model.parameters()),
        "loop_config": getattr(model.config, "loop_config", None) is not None,
        "weights_gib": weights_bytes / 2**30,
        "protocol": f"batch 1, greedy, fixed {args.new_tokens} new tokens, {args.count} segments after 1 warm-up",
    }
    inputs_all = []
    for row in rows:
        audio, rate = load_audio(row)
        inputs_all.append(
            (processor(text=prompt, audios=[(audio, rate)], return_tensors="pt").to("cuda"), len(audio) / rate)
        )

    def run(inputs):
        return model.generate(
            **inputs, max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens, do_sample=False, use_cache=True
        )

    with torch.inference_mode():
        run(inputs_all[0][0])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        latencies, tokens, outputs = [], 0, []
        for inputs, _ in inputs_all[1:]:
            started = time.perf_counter()
            generated = run(inputs)
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - started)
            new = generated[0, inputs["input_ids"].shape[1] :]
            tokens += new.numel()
            outputs.append(processor.tokenizer.decode(new, skip_special_tokens=True))
    receipt.update(
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        tokens=tokens,
        seconds=sum(latencies),
        tokens_per_s=tokens / sum(latencies),
        latency_per_segment_s=latencies,
        audio_seconds=sum(d for _, d in inputs_all[1:]),
        first_output=outputs[0],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in receipt.items() if k != "latency_per_segment_s"}, ensure_ascii=False), flush=True
    )


if __name__ == "__main__":
    main()
