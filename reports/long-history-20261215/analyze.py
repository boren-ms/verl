"""本实验 CPU 采集与配对分析；输出保留原始精度，不修改解码结果。"""

import collections
import gzip
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import blobfile as bf
import numpy as np
import preflight_reference as reference
from legacy_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
from recipe.phimm.reward.asr_response import get_hyp_text

CORPORA = ("earnings21", "earnings22", "coraal")
EXPECTED = {"earnings21": 44, "earnings22": 125, "coraal": 271}
ROOT = Path(sys.argv[1])
BASE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/long-history-"
ARCHIVE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/long-history-20261215/analysis"


def read_rows(uri, name):
    destination = ROOT / name
    if not destination.exists():
        bf.copy(uri, str(destination), overwrite=True)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    opener = gzip.open if name.endswith(".gz") else open
    with opener(destination, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    return rows, {"uri": uri, "sha256": digest, "bytes": destination.stat().st_size}


def load(variant, corpus):
    if variant == "original_h2":
        uri = reference.BASE + f"/val_data_gen/{corpus}/1400.jsonl"
    elif variant == "E7":
        uri = "az://orngwus2cresco/data/boren/outputs/v2611_eval/longform-v2d-eurs-s1400-e7-h2-seg30"
        uri += f"/val_data_gen/{corpus}/0.jsonl"
    else:
        uri = BASE + variant.lower() + f"-20261215/val_data_gen/{corpus}/0.jsonl"
    return read_rows(uri, f"{variant}-{corpus}.jsonl")


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "min": float(array.min()),
        **{f"p{quantile}": float(np.percentile(array, quantile)) for quantile in (25, 50, 75, 90, 95, 99)},
        "max": float(array.max()),
    }


def collect(variant):
    result = {"corpora": {}, "sources": {}}
    for corpus in CORPORA:
        rows, source = load(variant, corpus)
        assert len(rows) == EXPECTED[corpus], (variant, corpus, len(rows))
        counts = collections.Counter()
        audits = []
        recordings = []
        reference_hash = hashlib.sha256()
        for row in rows:
            detail = json.loads(row["asr_detail"])
            for key in ("n_err", "n_ref", "n_del", "n_sub", "n_ins"):
                if row.get(key) is not None:
                    counts[key] += int(row[key])
            parent = detail["extra_info"]["parent_audio_path"]
            truth = detail["reward_model"]["ground_truth"]
            reference_hash.update((parent + "\n" + truth + "\n").encode())
            recordings.append({"parent": parent, "n_err": int(row["n_err"]), "n_ref": int(row["n_ref"])})
            if variant in ("H2", "H4", "H8", "Hall"):
                assert len(detail["context_audit"]) == len(detail["segment_outputs"])
                history = reference.ContextPrompt(
                    "text", max_history={"H2": 2, "H4": 4, "H8": 8, "Hall": 1000000}[variant]
                )
                for output, actual, audit in zip(
                    detail["segment_outputs"], detail["previous_contexts"], detail["context_audit"], strict=True
                ):
                    assert audit["requested_history_segments"] == len(history.responses)
                    retained = tuple(history.responses)[audit["dropped_history_segments"] :]
                    expected = "\n".join(text for text in retained if text)
                    assert actual == (f"Previous context: {expected}" if expected else "")
                    assert len(retained) == audit["retained_history_segments"]
                    history.observe(output)
            for audit in detail.get("context_audit", []):
                assert audit is not None
                assert audit["untrimmed_prompt_bytes_equal"]
                assert audit["prompt_tokens"] <= 4096
                audits.append(audit)
        metrics = {**counts, "wer_pct": 100 * counts["n_err"] / counts["n_ref"], "n_recordings": len(rows)}
        metrics["reference_sha256_ordered"] = reference_hash.hexdigest()
        metrics["recordings"] = recordings
        if audits:
            metrics["audit_segments"] = len(audits)
            metrics["distributions"] = {
                key: distribution([audit[key] for audit in audits])
                for key in audits[0]
                if key != "untrimmed_prompt_bytes_equal"
            }
            trimmed = [audit for audit in audits if audit["dropped_history_segments"] > 0]
            metrics["trimmed_segments"] = len(trimmed)
            metrics["trimmed_segment_fraction"] = len(trimmed) / len(audits)
            metrics["mean_dropped_if_trimmed"] = (
                float(np.mean([audit["dropped_history_segments"] for audit in trimmed])) if trimmed else 0
            )
            metrics["retained_histogram"] = dict(
                sorted(collections.Counter(audit["retained_history_segments"] for audit in audits).items())
            )
        result["corpora"][corpus] = metrics
        result["sources"][corpus] = source
        if variant in ("H2", "H4", "H8", "Hall"):
            compressed = ROOT / f"{variant}-{corpus}.jsonl.gz"
            with open(ROOT / f"{variant}-{corpus}.jsonl", "rb") as incoming:
                with gzip.GzipFile(filename=str(compressed), mode="wb", compresslevel=3, mtime=0) as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
            source["archive_uri"] = ARCHIVE + "/" + compressed.name
            source["archive_bytes"] = compressed.stat().st_size
            source["archive_sha256"] = hashlib.sha256(compressed.read_bytes()).hexdigest()
            bf.copy(str(compressed), source["archive_uri"], overwrite=True)
        print(variant, corpus, metrics["wer_pct"], "trimmed", metrics.get("trimmed_segments"), flush=True)
    result["mean_wer_pct"] = float(np.mean([result["corpora"][corpus]["wer_pct"] for corpus in CORPORA]))
    destination = ROOT / f"collect-{variant}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)
    return result


def aligned_segments(words, segments):
    owners = reference.reference_indices(words, segments)
    grouped = [[] for _ in segments]
    for word, owner in zip(words, owners, strict=True):
        grouped[owner].append(word)
    return owners, grouped


def cumulative(outputs):
    counts = collections.Counter()
    histories = []
    for output in outputs:
        histories.append(counts.copy())
        counts.update(reference.words(get_hyp_text(output)))
    return histories


def content_analysis(variant):
    reference.normalize = _HFEnglishTextNormalizer()
    reference.STOP = (
        set(reference.normalize(" ".join(reference.COMMON_WORDS)).split())
        | set(reference.FILLER_WORD_KEYS)
        | {"s", "t", "d", "ll", "m", "re", "ve"}
    )
    legacy = json.loads((ROOT / f"legacy-{variant}.json").read_text())
    result = {"corpora": {}, "sources": {}}
    for corpus in CORPORA:
        rows, source = load(variant, corpus)
        baseline_rows, _ = load("H2", corpus)
        baseline = {
            json.loads(row["asr_detail"])["extra_info"]["parent_audio_path"]: json.loads(row["asr_detail"])
            for row in baseline_rows
        }
        sidecar, side_source = read_rows(
            reference.ROOT + f"/data/Evaluation/OpenLong_reference_text_consensus_v2/{corpus}.jsonl.gz",
            corpus + "-reference-sidecar.jsonl.gz",
        )
        sidecar = {row["parent_audio_path"]: row for row in sidecar}
        totals = {name: collections.Counter() for name in ("fixed_h2_past", "actual_context", "own_past")}
        counts = collections.Counter()
        mismatches = []
        expected_records = {record["parent"]: record for record in legacy["corpora"][corpus]["recordings"]}
        for index, row in enumerate(rows):
            detail = json.loads(row["asr_detail"])
            parent = detail["extra_info"]["parent_audio_path"]
            source_row = sidecar[parent]
            assert (
                source_row["text"]
                == detail["reward_model"]["ground_truth"]
                == baseline[parent]["reward_model"]["ground_truth"]
            )
            assert source_row["audio_path"] == [segment["audio_path"] for segment in detail["asr_segments"]]
            assert source_row["audio_path"] == [segment["audio_path"] for segment in baseline[parent]["asr_segments"]]
            ref = reference.words(source_row["text"])
            owners, refs = aligned_segments(
                ref, [reference.words(text) for text in source_row["segment_reference_texts"]]
            )
            outputs = detail["segment_outputs"]
            clean = [get_hyp_text(output, version=2609) for output in outputs]
            hyp = reference.words(" ".join(clean))
            _, hyps = aligned_segments(hyp, [reference.words(text) for text in clean])
            expected_row = expected_records[parent]
            expected = {op: expected_row[name] for op, name in (("D", "n_del"), ("S", "n_sub"), ("I", "n_ins"))}
            expected["total"] = expected_row["n_err"]
            alignment = reference.alignment(ref, hyp, expected)
            errors = collections.Counter(op for op, *_ in alignment if op != "M")
            if len(ref) != expected_row["n_ref"] or sum(errors.values()) != expected["total"]:
                mismatches.append(parent)
            assert not mismatches, mismatches
            counts.update(n_ref=len(ref), n_err=sum(errors.values()), **errors)
            contexts = {
                "fixed_h2_past": cumulative(baseline[parent]["segment_outputs"]),
                "actual_context": [
                    reference.words(reference.clean_context(context)) for context in detail["previous_contexts"]
                ],
                "own_past": cumulative(outputs),
            }
            for scope, histories in contexts.items():
                totals[scope].update(
                    reference.global_statistics(ref, refs, hyps, histories, alignment, "content", owners)
                )
            if index % 20 == 0:
                print("内容词", variant, corpus, index, flush=True)
        result["corpora"][corpus] = {
            "counts": dict(counts),
            "metrics": {key: reference.summarize(value) for key, value in totals.items()},
            "rescoring_mismatches": mismatches,
        }
        result["sources"][corpus] = {"hypotheses": source, "sidecar": side_source}
    result["alignment_audit"] = dict(reference.AUDIT)
    destination = ROOT / f"content-{variant}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)
    return result


def paired_bootstrap(variant):
    baseline = json.loads((ROOT / "legacy-H2.json").read_text())
    target = json.loads((ROOT / f"legacy-{variant}.json").read_text())
    rng = np.random.default_rng(0)
    result, draws = {}, []
    for corpus in CORPORA:
        before = {row["parent"]: row for row in baseline["corpora"][corpus]["recordings"]}
        after = {row["parent"]: row for row in target["corpora"][corpus]["recordings"]}
        assert before.keys() == after.keys()
        parents = sorted(before)
        assert all(before[parent]["n_ref"] == after[parent]["n_ref"] for parent in parents)
        assert all(
            before[parent]["normalized_reference_sha256"] == after[parent]["normalized_reference_sha256"]
            for parent in parents
        )
        refs = np.asarray([before[parent]["n_ref"] for parent in parents])
        delta = np.asarray([after[parent]["n_err"] - before[parent]["n_err"] for parent in parents])
        indices = rng.integers(0, len(parents), (2000, len(parents)))
        samples = 100 * delta[indices].sum(axis=1) / refs[indices].sum(axis=1)
        draws.append(samples)
        result[corpus] = {
            "delta_pp": float(100 * delta.sum() / refs.sum()),
            "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
        }
    samples = np.mean(draws, axis=0)
    result["mean"] = {
        "delta_pp": float(np.mean([result[corpus]["delta_pp"] for corpus in CORPORA])),
        "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
    }
    result["reps"], result["seed"], result["parent_order"] = 2000, 0, "sorted parent_audio_path"
    destination = ROOT / f"bootstrap-{variant}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    bf.copy(str(destination), ARCHIVE + "/" + destination.name, overwrite=True)
    return result


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    operation = sys.argv[2]
    for variant in sys.argv[3:]:
        if operation == "collect":
            collect(variant)
        elif operation == "content":
            content_analysis(variant)
        elif operation == "bootstrap":
            paired_bootstrap(variant)
        else:
            raise ValueError(operation)
    print("CPU 分析秒数", time.monotonic() - started, flush=True)
