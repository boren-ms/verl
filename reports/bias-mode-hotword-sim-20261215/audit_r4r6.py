"""核验新规则模拟的完成状态、加权计数和完整prompt极值。"""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
TOKENIZER = Path("/tmp/hotword-route-20261215/tokenizer")
CODE = Path("/tmp/bias-r4r6-code/plugins/phimm/src/recipe/phimm/agentic")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio_boundaries():
    from simulate_r4r6 import load_details

    headers = json.loads((ROOT / "eer-wave-header-audit.json").read_text())
    details = load_details("eer")
    sample_differences, segments, minimum = 0, 0, float("inf")
    for detail in details.values():
        for row in detail["asr_segments"]:
            path = row["audio_path"]
            if isinstance(path, list):
                assert len(path) == 1
                path = path[0]
            source, selector = path.rsplit("#", 1)
            start, end = map(float, selector.split(":"))
            rate, frames = headers[source]["sampling_rate"], headers[source]["frames"]
            assert rate == 16000
            old_samples = min(int(end * rate), frames) - int(start * rate)
            stop = frames if end == frames / rate else int(end * rate)
            exact_samples = max(int(start * rate) + 1, min(stop, frames)) - int(start * rate)
            minimum = min(minimum, exact_samples / rate)
            sample_differences += old_samples != exact_samples
            old_embeds = (((old_samples - 400) // 160 + 1) + 7) // 8
            exact_samples = max(exact_samples, int(0.16 * rate))
            exact_embeds = (((exact_samples - 400) // 160 + 1) + 7) // 8
            assert old_embeds == exact_embeds, path
            segments += 1
    assert segments == 3889
    return {
        "wave_headers": len(headers),
        "segments": segments,
        "minimum_seconds": minimum,
        "eof_sample_differences": sample_differences,
        "audio_embedding_count_differences": 0,
    }


def runtime():
    resources = {
        "node": platform.node(),
        "python": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        "threads": {
            name: os.getenv(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "DOTNET_PROCESSOR_COUNT",
                "TOKENIZERS_PARALLELISM",
            )
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("tokenizers", "transformers", "nltk", "wordfreq", "rapidfuzz")
        },
        "sha256": {
            str(path): sha256(path)
            for path in [
                *(CODE / name for name in ("context_prompt.py", "hotword_rules.py", "agent_loop.py")),
                ROOT / "context_prompt_snapshot.py",
                ROOT / "simulate_r4r6.py",
                TOKENIZER / "tokenizer.json",
            ]
        },
    }
    assert resources["CUDA_VISIBLE_DEVICES"] == ""
    assert resources["nice"] >= 19
    assert resources["sha256"][str(ROOT / "context_prompt_snapshot.py")] == (
        "47ae104b674736236296e2fffc0e33e500fdbd0cf884b26132d142443f4e3a17"
    )
    return resources


def audit(suite, tokenizer):
    data = json.loads((ROOT / f"{suite}-r4r6-summary.json").read_text())
    progress = json.loads((ROOT / f"{suite}-r4r6-progress.json").read_text())
    aggregate, recordings, prompts = ("v3", 125, 3889) if suite == "eer" else ("OpenLong", 440, 44692)
    assert progress["finished"] == progress["total"] == recordings
    assert data["segments"][aggregate]["segments"] == prompts
    total = data["datasets"][aggregate]
    children = {scope: values for scope, values in data["datasets"].items() if scope != aggregate}
    for condition, values in total.items():
        assert values["prompts"] == prompts
        assert values["recordings"] == recordings
        for field in (
            "errors",
            "denominator",
            "reference_words",
            "entries",
            "wrong_entries",
            "covered_strict",
            "fixed_strict",
            "oracle_strict",
            "full_over_4096",
            "budget_pruned_prompts",
        ):
            assert values[field] == sum(child[condition][field] for child in children.values()), (condition, field)
        for field in ("max_tokens", "max_full_tokens", "max_entries"):
            assert values[field] == max(child[condition][field] for child in children.values())
        assert values["covered_strict"] <= min(values["fixed_strict"], values["oracle_strict"])
        assert values["fixed_strict"] <= values["errors"]
        assert abs(values["wrong_pct"] + values["precision_pct"] - 100) < 1e-10
    for condition in ("B2", "B3"):
        before, after = total[condition + "-unprotected"], total[condition]
        assert after["full_over_4096"] == after["prompts_over_4096"] == 0
        assert after["max_full_tokens"] <= 4096
        assert before["entries"] - after["entries"] == after["terms_dropped"] - before["terms_dropped"]
        assert after["budget_pruned_prompts"] == before["full_over_4096"]
    expected_oracle = 161 if suite == "eer" else 24671
    assert total["B1"]["oracle_strict"] == expected_oracle
    with gzip.open(ROOT / f"{suite}-r4r6-maxima.json.gz", "rt") as stream:
        witnesses = json.load(stream)
    for identity, witness in witnesses.items():
        if identity.endswith("/word_block"):
            tokens = len(tokenizer.encode(witness["prompt"], add_special_tokens=False))
        else:
            tokens = (
                sum(len(tokenizer(part).input_ids) for part in witness["full_text"].split("<audio>"))
                + witness["audio_embed_tokens"]
            )
        assert tokens == witness["tokens"], identity
        if identity.split("/")[-2] in {"B2", "B3"}:
            assert tokens <= 4096, identity
        if witness["prompt"]:
            differences = set()
            for prompt in (witness["prompt"], witness["prompt"][:128], witness["prompt"][:256]):
                full = witness["full_text"].replace(witness["prompt"], prompt, 1)
                chunked = sum(len(tokenizer(part).input_ids) for part in full.split("<audio>"))
                joined = len(tokenizer.encode(full, add_special_tokens=False))
                differences.add(chunked - joined)
            assert len(differences) == 1, (identity, differences)
    if suite == "eer":
        assert {key: values["covered_strict"] for key, values in total.items()} == {
            "B1": 59,
            "B2-unprotected": 54,
            "B2": 54,
            "B3-unprotected": 74,
            "B3": 73,
        }
    return {"recordings": recordings, "prompts": prompts, "maxima_replayed": len(witnesses), "passed": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-only", action="store_true")
    parser.add_argument("--suite", choices=("eer", "openlong"))
    args = parser.parse_args()
    result = {"runtime": runtime()}
    if not args.runtime_only:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
        suites = (args.suite,) if args.suite else ("eer", "openlong")
        result["suites"] = {suite: audit(suite, tokenizer) for suite in suites}
        result["eer_audio_boundaries"] = audio_boundaries()
    filename = "r4r6-runtime-audit.json" if args.runtime_only else "r4r6-validation.json"
    if args.suite:
        filename = args.suite + "-" + filename
    (ROOT / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
