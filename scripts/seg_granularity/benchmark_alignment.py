import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "runtime/plugins/vibevoice_asr/src"))
    specification = importlib.util.spec_from_file_location("e0_postproc", root / "runtime/postproc.py")
    e0 = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(e0)
    details = root / "dais/scores/M0/r1/en/details.jsonl"
    row = json.loads(details.open().readline())
    segments, _ = e0.me.parse_row(row)
    selected = [item for item in segments if 3 < item["end_s"] - item["start_s"] < 30 and item["text"].strip()]
    selected = selected[: args.samples]
    audio = e0.Audio(root / "dais/prepared/audio" / f"{row['id']}.wav")
    started = time.monotonic()
    aligner = e0.Aligner(threads=1, device=args.device, cache=None)
    loaded = time.monotonic()
    successes = []
    for segment in selected:
        times = aligner.align(audio, segment["start_s"], segment["end_s"], e0.text_units(segment["text"], "en"))
        successes.append(times is not None)
    duration = sum(segment["end_s"] - segment["start_s"] for segment in selected)
    result = dict(
        audio_s=duration,
        model_load_s=loaded - started,
        elapsed_alignment_s=time.monotonic() - loaded,
        success=all(successes),
        samples=len(selected),
        device=args.device,
        cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        threads=1,
    )
    (root / f"alignment-{args.device}-benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
