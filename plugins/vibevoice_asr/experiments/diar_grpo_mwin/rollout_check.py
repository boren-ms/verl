"""verl-rollout input contract + single-request throughput for the MOSS vLLM plugin.

verl's vLLM rollout server (``verl/workers/rollout/vllm_rollout/vllm_async_server.py``)
calls ``AsyncLLM.generate`` with ``TokensPrompt(prompt_token_ids=..., multi_modal_data={"audio": [...]})``
where the prompt ids contain the *unexpanded* ``<|audio_start|><|audio_pad|><|audio_end|>``.
This script feeds MOSS windows that way (one request at a time, greedy, logprobs on as in RL)
and compares each output with (a) the text-prompt ``LLM.generate`` path used by
``moss.window_decode`` and (b) the HF official raw output of the same window, and reports
single-request decode speed (tokens/s) and RTF.

usage: python rollout_check.py HF_RUN_DIR DATASET N_WINDOWS OUT.json
"""

import asyncio
import glob
import json
import sys
import time
import uuid

import numpy as np

MODEL = "/root/data/bmc/models/moss-10304d92"


async def main(HF_RUN, DS, N, OUT):
    import moss_transcribe_diarize.inference_utils as iu
    from transformers import AutoProcessor
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, fix_mistral_regex=True)
    sr = proc.feature_extractor.sampling_rate
    text = proc.apply_chat_template(iu.build_transcription_messages("w"), tokenize=False, add_generation_prompt=True)
    ids = proc.tokenizer.encode(text, add_special_tokens=False)
    rows = [
        json.loads(ln) for p in sorted(glob.glob(f"{HF_RUN}/{DS}/w*/details.raw.jsonl")) for ln in open(p) if ln.strip()
    ]
    windows = [(r, w) for r in sorted(rows, key=lambda r: r["id"]) for w in r["windows"]][:N]
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=MODEL,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=69632,
            gpu_memory_utilization=0.85,
            limit_mm_per_prompt={"audio": 1},
            seed=0,
        )
    )
    sp = SamplingParams(temperature=0.0, max_tokens=65536, logprobs=0, skip_special_tokens=True)
    cache, res = {}, []
    for r, w in windows:
        if r["id"] not in cache:
            cache = {r["id"]: iu.load_audio_item(r["audio_path"], sampling_rate=sr)}
        wav = cache[r["id"]]
        a = wav[int(round(w["offset"] * sr)) : int(round((w["offset"] + w["length"]) * sr))].astype(np.float32)
        out = {}
        for name, prompt in (
            ("tokens", TokensPrompt(prompt_token_ids=ids, multi_modal_data={"audio": [(a, sr)]})),
            ("text", {"prompt": text, "multi_modal_data": {"audio": (a, sr)}}),
        ):
            t = time.monotonic()
            async for o in engine.generate(prompt, sp, uuid.uuid4().hex):
                final = o
            dt = time.monotonic() - t
            c = final.outputs[0]
            out[name] = {
                "raw": c.text.strip(),
                "prompt_len": len(final.prompt_token_ids),
                "tokens": len(c.token_ids),
                "logprobs": c.logprobs is not None and len(c.logprobs) == len(c.token_ids),
                "s": dt,
            }
        res.append(
            {
                "id": r["id"],
                "index": w["index"],
                "audio_s": len(a) / sr,
                "hf_prompt_len": w["prompt_len"],
                "hf_tokens": w["generated_tokens"],
                "hf_s": w["elapsed_s"],
                "tokens_eq_text": out["tokens"]["raw"] == out["text"]["raw"],
                "tokens_eq_hf": out["tokens"]["raw"] == w["raw"],
                **{f"{k}_{m}": v[m] for k, v in out.items() for m in v if m != "raw"},
            }
        )
        print(json.dumps(res[-1]), flush=True)
    tok = sum(x["tokens_tokens"] for x in res)
    summary = {
        "windows": len(res),
        "tokens_prompt_eq_text_prompt": sum(x["tokens_eq_text"] for x in res),
        "tokens_prompt_eq_hf": sum(x["tokens_eq_hf"] for x in res),
        "prompt_len_eq_hf": sum(x["tokens_prompt_len"] == x["hf_prompt_len"] for x in res),
        "logprobs_ok": sum(x["tokens_logprobs"] for x in res),
        "vllm_single_tok_per_s": tok / sum(x["tokens_s"] for x in res),
        "vllm_single_rtf": sum(x["tokens_s"] for x in res) / sum(x["audio_s"] for x in res),
        "hf_tok_per_s": sum(x["hf_tokens"] for x in res) / sum(x["hf_s"] for x in res),
        "hf_rtf": sum(x["hf_s"] for x in res) / sum(x["audio_s"] for x in res),
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    json.dump({"summary": summary, "windows": res}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]))
