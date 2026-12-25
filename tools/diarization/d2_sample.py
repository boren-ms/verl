"""D2：冻结 seed 在全部 1768 窗生成 greedy 与 T1.0 n8，不训练。"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

DATA_SHA = "0982b2eb29e546478f4631e5e1e502706f11771e1b5dca8cebc01a6ccfddb955"


def load_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("Training data differs from frozen v2")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 1768 or len({row["id"] for row in rows}) != 1768:
        raise ValueError("Expected exactly 1768 unique training windows")
    return rows


def sample(args):
    rows = load_rows(args.data)[args.shard :: 8]
    import vllm_moss_td

    vllm_moss_td.register()
    import moss_transcribe_diarize.inference_utils as iu
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from recipe.phimm.utils.audio import load_audio, set_chunk_load_mode

    set_chunk_load_mode("indexed")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, fix_mistral_regex=True)
    prompt = processor.apply_chat_template(
        iu.build_transcription_messages("window"), tokenize=False, add_generation_prompt=True
    )
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=69632,
        gpu_memory_utilization=0.85,
        limit_mm_per_prompt={"audio": 1},
        seed=0,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"raw-{args.shard}.jsonl"
    counts = Counter()
    candidate_keys = set()
    if path.exists():
        for result in map(json.loads, path.read_text().splitlines()):
            key = (result["id"], result["temperature"], result["candidate"])
            if key in candidate_keys:
                raise ValueError("Duplicate archived candidate; do not silently resume")
            candidate_keys.add(key)
            counts[key[:2]] += 1
    for (identifier, temperature), count in counts.items():
        if (
            identifier not in {row["id"] for row in rows}
            or temperature not in (0.0, 1.0)
            or count != (1 if temperature == 0 else 8)
        ):
            raise ValueError("Partial or foreign sampling group; inspect before recovery")
    with path.open("a", buffering=1) as stream:
        for start in range(0, len(rows), 2):
            batch = rows[start : start + 2]
            requests = []
            for row in batch:
                wav, sr = load_audio({"audio_path": row["audio_path"]})
                if sr != 16000 or abs(len(wav) / sr - row["audio_length"]) >= 0.002:
                    raise ValueError("Audio selector differs from the frozen training window")
                requests.append({"prompt": prompt, "multi_modal_data": {"audio": (wav, sr)}})
            for temperature in (0.0, 1.0):
                indices = [i for i, row in enumerate(batch) if not counts[row["id"], temperature]]
                if not indices:
                    continue
                params = SamplingParams(
                    temperature=temperature,
                    n=1 if temperature == 0 else 8,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=65536,
                    skip_special_tokens=True,
                )
                before = time.monotonic()
                outputs = llm.generate([requests[i] for i in indices], params, use_tqdm=False)
                for i, output in zip(indices, outputs, strict=True):
                    expected = 1 if temperature == 0 else 8
                    if len(output.outputs) != expected:
                        raise ValueError("Unexpected vLLM candidate count")
                    values = [
                        {
                            "id": batch[i]["id"],
                            "temperature": temperature,
                            "candidate": j,
                            "raw": candidate.text.strip(),
                            "prompt_tokens": len(output.prompt_token_ids),
                            "generated_tokens": len(candidate.token_ids),
                            "finish_reason": candidate.finish_reason,
                            "batch_seconds": time.monotonic() - before,
                            "sampling_seed": 0,
                        }
                        for j, candidate in enumerate(output.outputs)
                    ]
                    stream.write("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values))
                    counts[batch[i]["id"], temperature] = expected
                print(
                    json.dumps(
                        {
                            "shard": args.shard,
                            "start": start,
                            "temperature": temperature,
                            "seconds": time.monotonic() - before,
                        }
                    ),
                    flush=True,
                )
    if sum(counts.values()) != len(rows) * 9:
        raise ValueError("Incomplete shard coverage")
    (args.out / f"sample-{args.shard}.done").write_text(
        json.dumps({"windows": len(rows), "candidates": sum(counts.values())})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--shard", type=int, choices=range(8), required=True)
    sample(parser.parse_args())
