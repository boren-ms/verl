"""用冻结的 E7 HF normalizer 和原 batch_error_rate 精确重打分。"""

import collections
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import blobfile as bf
import kaldialign
from legacy_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
from recipe.phimm.reward.asr_response import get_hyp_text

CORPORA = ("earnings21", "earnings22", "coraal")
NORMALIZE = _HFEnglishTextNormalizer()
ARCHIVE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/long-history-20261215/analysis"


def score(task):
    parent, truth, hypothesis = task
    ref = tuple(NORMALIZE(truth.strip()).split())
    hyp = tuple(NORMALIZE(hypothesis.strip()).split())
    counts = kaldialign.batch_error_rate([ref], [hyp], merge_compounds=True)
    return {
        "parent": parent,
        "n_ref": max(int(counts["ref_len"]), 1),
        "n_err": int(counts["total"]),
        "n_del": int(counts["del"]),
        "n_sub": int(counts["sub"]),
        "n_ins": int(counts["ins"]),
        "normalized_reference_sha256": hashlib.sha256(" ".join(ref).encode()).hexdigest(),
    }


def run(root, variant):
    result = {"scorer_commit": "bbd5f52d3", "corpora": {}, "workers": 2}
    started = time.monotonic()
    for corpus in CORPORA:
        tasks = []
        for line in (root / f"{variant}-{corpus}.jsonl").read_text().splitlines():
            row = json.loads(line)
            detail = json.loads(row["asr_detail"])
            tasks.append(
                (
                    detail["extra_info"]["parent_audio_path"],
                    detail["reward_model"]["ground_truth"],
                    get_hyp_text(detail["segment_outputs"], version=2609),
                )
            )
        recordings = []
        with multiprocessing.Pool(2) as pool:
            for record in pool.imap_unordered(score, tasks):
                recordings.append(record)
                if len(recordings) % 10 == 0:
                    print("旧 HF 精确重打分", variant, corpus, len(recordings), "/", len(tasks), flush=True)
        recordings.sort(key=lambda record: record["parent"])
        counts = collections.Counter()
        for record in recordings:
            counts.update({key: record[key] for key in ("n_err", "n_ref", "n_del", "n_sub", "n_ins")})
        assert counts["n_err"] == counts["n_del"] + counts["n_sub"] + counts["n_ins"]
        result["corpora"][corpus] = {
            **counts,
            "wer_pct": 100 * counts["n_err"] / counts["n_ref"],
            "n_recordings": len(recordings),
            "recordings": recordings,
        }
        print(variant, corpus, result["corpora"][corpus]["wer_pct"], dict(counts), flush=True)
    result["mean_wer_pct"] = sum(result["corpora"][corpus]["wer_pct"] for corpus in CORPORA) / 3
    result["elapsed_seconds"] = time.monotonic() - started
    destination = root / f"legacy-{variant}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)
    print(variant, "旧 HF 均值", result["mean_wer_pct"], "CPU 秒", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    for variant in sys.argv[2:]:
        run(Path(sys.argv[1]), variant)
