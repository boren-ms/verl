"""Retry malformed saved M3b windows without changing subsequent memory inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .format import clean_text, window_plan
from .memory import Exemplar, build_prefix, local_segments, map_window, replay_windows
from .transcript_parser import TranscriptStreamParser


class _SpanParser(TranscriptStreamParser):
    def __init__(self, text):
        super().__init__()
        self.source = text
        self.position = 0
        self.start_position = 0
        self.end_position = 0
        self.spans = []

    def _emit_segment(self, emit):
        def capture(segment):
            if clean_text(segment.text):
                self.spans.append((self.start_position, self.end_position))
            emit(segment)

        super()._emit_segment(capture)

    def scan(self):
        for position, character in enumerate(self.source):
            self.position = position
            previous = self._state
            self.feed_into(character, lambda segment: None)
            if character == "[" and self._state == self._READ_START and not self._token:
                self.start_position = self.position
            if previous == self._READ_END and self._state == self._AFTER_END:
                self.end_position = self.position + 1
        self.close()
        return self.spans


def quality(raw):
    """Count non-whitespace characters covered by valid upstream-parser spans."""
    spans = _SpanParser(raw).scan()
    total = sum(not character.isspace() for character in raw)
    retained = sum(sum(not character.isspace() for character in raw[start:end]) for start, end in spans)
    dropped = total - retained
    return {
        "total_characters": total,
        "discarded_characters": dropped,
        "valid_segments": len(spans),
        "unqualified": bool(total and (not spans or dropped * 2 >= total)),
    }


def local_windows(windows):
    """Yield effective windows with absolute times and original local speaker labels."""
    for window, mapping in zip(sorted(windows, key=lambda item: item["index"]), replay_windows(windows), strict=True):
        children = window.get("format_fallback")
        if children is None:
            yield window, local_segments(mapping)
        else:
            for child in children:
                child_mapping = map_window(
                    child["raw"],
                    exemplars=[],
                    prefix_len=child["prefix_len"],
                    window_offset=child["offset"],
                    next_global=1,
                )
                yield child, local_segments(child_mapping)


def retry_row(row, wav, sr, generate, *, prompt_text, config, max_new_tokens):
    """Keep the saved 90 s memory trajectory; replace only failed scoring units."""
    if row.get("mode") != "m3b" or row["window_seconds"] != 90:
        raise ValueError("format fallback requires saved 90 s M3b decoding")
    if any("format_fallback" in window for window in row["windows"]):
        raise ValueError("input already contains format fallback")
    output = {**row, "windows": []}
    next_index = max(window["index"] for window in row["windows"]) + 1
    elapsed = 0.0
    for window in row["windows"]:
        assessment = quality(window["raw"])
        if not assessment["unqualified"]:
            output["windows"].append(window)
            continue
        prefix, placed, prefix_len = build_prefix(
            wav,
            sr,
            [Exemplar(**exemplar) for exemplar in window["exemplars"]],
            gap_s=config.gap_s,
            prefix_gap_s=config.prefix_gap_s,
        )
        if abs(prefix_len - window["prefix_len"]) > 0.001:
            raise ValueError("saved prefix length does not match reconstructed prefix")
        if placed != [Exemplar(**exemplar) for exemplar in window["exemplars"]]:
            raise ValueError("saved prefix placements changed")
        plan = window_plan(window["length"], 30.0)
        audios = [
            np.concatenate(
                [
                    prefix,
                    wav[round((window["offset"] + offset) * sr) : round((window["offset"] + offset + length) * sr)],
                ]
            ).astype(np.float32)
            for offset, length in plan
        ]
        started = time.monotonic()
        results = generate(prompt_text, audios, sr)
        spent = time.monotonic() - started
        elapsed += spent
        if len(results) != len(plan):
            raise ValueError("backend returned an incomplete fallback batch")
        children = []
        for (offset, length), result in zip(plan, results, strict=True):
            children.append(
                {
                    **result,
                    "index": next_index,
                    "parent_index": window["index"],
                    "offset": window["offset"] + offset,
                    "length": length,
                    "prefix_len": prefix_len,
                    "truncated": result["generated_tokens"] >= max_new_tokens,
                    "format_quality": quality(result["raw"]),
                }
            )
            next_index += 1
        output["windows"].append(
            {**window, "format_quality": assessment, "format_fallback": children, "fallback_generate_s": spent}
        )
    output["format_fallback_generate_s"] = elapsed
    output["generate_s"] = row["generate_s"] + elapsed
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--path-map", action="append", default=[])
    args = parser.parse_args(argv)
    import moss_transcribe_diarize.inference_utils as iu

    from .memory import MemoryConfig
    from .window_decode import VllmBackend

    config = json.loads(args.config.read_text())
    if config["mode"] != "m3b" or config["window_seconds"] != 90 or config.get("backend") != "vllm":
        raise ValueError("expected a saved vLLM 90 s M3b configuration")
    rows = [json.loads(line) for line in args.raw.read_text().splitlines() if line.strip()]
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate input recording IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("output already exists; choose a fresh run path")
    backend = None
    started = time.monotonic()
    with args.output.open("x") as output:
        for row in rows:
            if not any(quality(window["raw"])["unqualified"] for window in row["windows"]):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                continue
            if backend is None:
                backend = VllmBackend(
                    args.model,
                    max_model_len=config["max_model_len"],
                    gpu_memory_utilization=config["gpu_memory_utilization"],
                    max_new_tokens=config["max_new_tokens"],
                    seed=config["seed"],
                )
            path = row["audio_path"]
            for remap in args.path_map:
                old, new = remap.split("=", 1)
                path = path.replace(old, new)
            sr = config["sampling_rate"]
            wav = iu.load_audio_item(path, sampling_rate=sr)
            if abs(len(wav) / sr - row["duration"]) > 0.05:
                raise ValueError("recording duration does not match saved decoding")
            result = retry_row(
                row,
                wav,
                sr,
                backend.generate,
                prompt_text=config["prompt_text"],
                config=MemoryConfig(**config["memory_config"]),
                max_new_tokens=config["max_new_tokens"],
            )
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
    receipt = {
        "source_sha256": hashlib.sha256(args.raw.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "recordings": len(rows),
        "worker_wall_s": time.monotonic() - started,
    }
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
