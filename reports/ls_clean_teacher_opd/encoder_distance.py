"""Diagnostic: distance between seed encoder outputs for paired clean and noisy LS test audio.

For every utterance of the simulated LS test-clean/test-other (seed0) sets, the
frozen seed's audio encoder is run on the noisy waveform and on its clean
LibriSpeech source. Distances are reported for the encoder output and for the
projector output (the vectors the decoder actually receives):

* ``frame_cos``: mean over aligned frames of ``1 - cos(noisy_t, clean_t)``
  (frames are aligned from the start and truncated to the shorter sequence);
* ``pooled_cos``: ``1 - cos`` of the time-averaged vectors;
* ``rel_l2``: ``||noisy - clean||_F / ||clean||_F`` over aligned frames.

Run one process per GPU::

    python reports/ls_clean_teacher_opd/encoder_distance.py --shard $i --num-shards 8 --output /tmp/ls-opd/encdist
"""

import argparse
import json
from pathlib import Path

import blobfile as bf
import torch
import torch.nn.functional as F

SETS = {
    "ls_test_clean_seed0": "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/renders/test-clean_seed0/data_zip.jsonl",
    "ls_test_other_seed0": "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/renders/test-other_seed0/data_zip.jsonl",
}
MODEL = "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/"


def distances(noisy, clean):
    length = min(noisy.shape[0], clean.shape[0])
    a, b = noisy[:length].float(), clean[:length].float()
    return {
        "frame_cos": (1 - F.cosine_similarity(a, b, dim=-1)).mean().item(),
        "pooled_cos": (1 - F.cosine_similarity(noisy.float().mean(0), clean.float().mean(0), dim=0)).item(),
        "rel_l2": (torch.linalg.norm(a - b) / torch.linalg.norm(b).clamp_min(1e-8)).item(),
        "frames_noisy": int(noisy.shape[0]),
        "frames_clean": int(clean.shape[0]),
    }


@torch.no_grad()
def encode(embedding, extractor, audio, device):
    features = extractor([audio], return_tensors="pt")
    inputs = features["input_audio_embeds"].to(device=device, dtype=torch.bfloat16)
    mask = features["audio_attention_mask"].to(device)
    encoded, masks = embedding.encoder(inputs, mask)
    projected, _ = embedding.get_audio_features(inputs, mask, audio_embed_sizes=features["audio_embed_sizes"])
    size = int(features["audio_embed_sizes"][0])
    return encoded[0], projected[0, :size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=0, help="debug: stop after this many utterances")
    parser.add_argument(
        "--embedding-state",
        type=Path,
        default=None,
        help="trained encoder/projector weights from encoder_delta.py (HF names); default: the seed's",
    )
    arguments = parser.parse_args()

    import hf_qwen35_audio  # noqa: F401  registers the model classes
    from transformers import AutoModelForCausalLM, AutoProcessor

    from recipe.phimm.utils.audio import load_audio
    from verl.utils.fs import copy_to_local

    torch.set_num_threads(4)
    device = torch.device("cuda", arguments.shard % torch.cuda.device_count())
    local = copy_to_local(arguments.model)
    processor = AutoProcessor.from_pretrained(local)
    extractor = processor.audio_feature_extractor
    model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.bfloat16)
    embedding = model.model.embed_tokens_extend
    del model
    if arguments.embedding_state is not None:
        prefix = "model.embed_tokens_extend."
        state = torch.load(arguments.embedding_state, map_location="cpu")
        assert all(name.startswith(prefix) for name in state), "expected HF names under model.embed_tokens_extend."
        result = embedding.load_state_dict({name[len(prefix) :]: value for name, value in state.items()}, strict=False)
        assert not result.unexpected_keys, result.unexpected_keys
        loaded = len(state)
        print(json.dumps({"embedding_state": str(arguments.embedding_state), "loaded": loaded}))
    embedding = embedding.to(device).eval()

    rows = []
    for source, manifest in SETS.items():
        with bf.BlobFile(manifest, "rb") as stream:
            rows.extend((source, json.loads(line)) for line in stream)
    arguments.output.mkdir(parents=True, exist_ok=True)
    destination = arguments.output / f"shard{arguments.shard:02d}.jsonl"
    with destination.open("w") as stream:
        for index, (source, row) in enumerate(rows):
            if index % arguments.num_shards != arguments.shard:
                continue
            if arguments.limit and index >= arguments.limit * arguments.num_shards:
                break
            noisy = load_audio({"audio_path": row["audio_path"]})
            clean = load_audio({"audio_path": row["upstream_audio_path"]})
            noisy_encoded, noisy_projected = encode(embedding, extractor, noisy, device)
            clean_encoded, clean_projected = encode(embedding, extractor, clean, device)
            record = {
                "source": source,
                "id": row["id"],
                "encoder": distances(noisy_encoded, clean_encoded),
                "projector": distances(noisy_projected, clean_projected),
                "seconds_noisy": len(noisy[0]) / noisy[1],
                "seconds_clean": len(clean[0]) / clean[1],
            }
            stream.write(json.dumps(record) + "\n")
    print(json.dumps({"shard": arguments.shard, "output": str(destination)}))


if __name__ == "__main__":
    main()
