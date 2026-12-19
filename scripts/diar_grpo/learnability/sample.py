"""Frozen-seed, stratified 600 s window sampling. This never runs training."""

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

DATA_SHA = "0982b2eb29e546478f4631e5e1e502706f11771e1b5dca8cebc01a6ccfddb955"


def prepare(data, out):
    assert hashlib.sha256(data.read_bytes()).hexdigest() == DATA_SHA
    sources = defaultdict(list)
    for line in data.read_text().splitlines():
        row = json.loads(line)
        sources[row["source"]].append(row)
    rng = random.Random(20261219)
    selected = []
    for source, rows in sorted(sources.items()):
        selected.extend(rng.sample(sorted(rows, key=lambda r: r["id"]), 50))
    rng.shuffle(selected)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "selected.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    receipt = {
        "seed": 20261219,
        "data_sha256": DATA_SHA,
        "selected_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "sources": {s: {"population": len(rows), "sample": 50} for s, rows in sources.items()},
        "sessions": {s: len({r["session"] for r in selected if r["source"] == s}) for s in sources},
    }
    (out / "selection.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


def sample(args):
    import vllm_moss_td

    vllm_moss_td.register()
    import moss_transcribe_diarize.inference_utils as iu
    from recipe.phimm.utils.audio import load_audio, set_chunk_load_mode
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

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
        seed=20261219 + args.shard,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
    )
    rows = [json.loads(x) for x in (args.out / "selected.jsonl").read_text().splitlines()][args.shard :: 8]
    path = args.out / f"raw-{args.shard}.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["temperature"]) for r in map(json.loads, path.read_text().splitlines())}
    with path.open("a", buffering=1) as stream:
        for start in range(0, len(rows), 2):
            batch = rows[start : start + 2]
            requests = []
            for row in batch:
                wav, sr = load_audio({"audio_path": row["audio_path"]})
                assert sr == 16000 and abs(len(wav) / sr - row["audio_length"]) < 0.002
                requests.append({"prompt": prompt, "multi_modal_data": {"audio": (wav, sr)}})
            for temperature in (0.0, 1.0, 1.2):
                indices = [i for i, row in enumerate(batch) if (row["id"], temperature) not in done]
                if not indices:
                    continue
                params = SamplingParams(
                    temperature=temperature,
                    n=1 if temperature == 0 else 16,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=65536,
                    skip_special_tokens=True,
                )
                before = time.monotonic()
                outputs = llm.generate([requests[i] for i in indices], params, use_tqdm=False)
                for i, output in zip(indices, outputs, strict=True):
                    for j, candidate in enumerate(output.outputs):
                        stream.write(
                            json.dumps(
                                {
                                    "id": batch[i]["id"],
                                    "temperature": temperature,
                                    "candidate": j,
                                    "raw": candidate.text.strip(),
                                    "prompt_tokens": len(output.prompt_token_ids),
                                    "generated_tokens": len(candidate.token_ids),
                                    "finish_reason": candidate.finish_reason,
                                    "batch_seconds": time.monotonic() - before,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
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
    (args.out / f"sample-{args.shard}.done").write_text(str(time.time()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--shard", type=int)
    a = p.parse_args()
    if a.shard is None:
        prepare(a.data, a.out)
    else:
        sample(a)
