"""在隔离 CPU 目录中，用冻结 R4 输入和 scorer 检查 MBR。"""

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import signal
import threading
import time
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def stamp():
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST")


def save(filename, value):
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_suffix(filename.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(filename)


def evaluation_vector(record, r4):
    # 冻结 R6 对 empty_reference 不计最终指标；不能把缺失计数伪造为零。
    if record["empty_reference"]:
        return None
    return r4.vector(record).tolist()


def failed_selection(greedy, temperature, count, variant, r4):
    """无有效候选时记录缺测，不能用 greedy 或前缀外候选冒充选择结果。"""
    return {
        "id": greedy["id"],
        "source": greedy["source"],
        "session": greedy["session"],
        "temperature": temperature,
        "n": count,
        "variant": variant,
        "candidate": None,
        "valid_candidates": 0,
        "risk": None,
        "empty_reference": greedy["empty_reference"],
        "selection_failed": "no_valid_candidates_in_prefix",
        "greedy_vector": evaluation_vector(greedy, r4),
        "selected_vector": None,
    }


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selection_coverage(rows):
    failures = [row["id"] for row in rows if row.get("selection_failed")]
    scored = [row for row in rows if not row["empty_reference"]]
    evaluated = [row for row in scored if not row.get("selection_failed")]
    return evaluated, {
        "full_coverage_evaluable": not failures,
        "selection_windows": len(rows),
        "successful_selection_windows": len(rows) - len(failures),
        "expected_windows": len(scored),
        "evaluated_windows": len(evaluated),
        "missing_windows": failures,
    }


def choose_mbr(der, text, joint=False):
    der, text = np.asarray(der, dtype=float), np.asarray(text, dtype=float)
    assert der.shape == text.shape and der.ndim == 2 and der.shape[0] == der.shape[1]
    count = len(der)
    assert count > 0
    if count == 1:
        return 0, [0.0]
    mask = ~np.eye(count, dtype=bool)

    def mean_risk(matrix):
        usable = mask & np.isfinite(matrix)
        totals = np.where(usable, matrix, 0).sum(axis=0)
        counts = usable.sum(axis=0)
        return np.divide(totals, counts, out=np.zeros(count), where=counts > 0)

    risk = mean_risk(der)
    if joint:
        risk = 0.5 * risk + 0.5 * mean_risk(text)
    return int(np.argmin(risk)), risk.tolist()


def training_guard(job, stopped):
    failures = 0
    while not stopped.is_set():
        try:
            with urllib.request.urlopen("http://127.0.0.1:8265/api/jobs/", timeout=5) as response:
                jobs = json.load(response)
            matching = [row for row in jobs if row.get("submission_id") == job]
            if len(matching) != 1 or matching[0]["status"] != "RUNNING":
                raise RuntimeError("宿主训练不再 RUNNING")
            failures = 0
        except Exception as error:
            failures += 1
            print(stamp(), "宿主训练守卫", repr(error), flush=True)
            if failures >= 2 or isinstance(error, RuntimeError):
                assert os.getsid(0) == os.getpid(), "必须独立 setsid，禁止误杀宿主进程组"
                os.killpg(os.getpgrp(), signal.SIGTERM)
                return
        stopped.wait(10)


def grouped_rows(filename):
    values = defaultdict(list)
    for row in json.loads(filename.read_text()):
        values[row["session_id"]].append(row)
    return values


def grouped_rttm(filename):
    values = defaultdict(list)
    for line in filename.read_text().splitlines():
        fields = line.split()
        values[fields[1]].append(fields)
    return values


def pairwise(samples, batch, frozen, meeting_eval):
    count = len(samples)
    der, text = np.full((count, count), np.nan), np.full((count, count), np.nan)
    np.fill_diagonal(der, 0)
    np.fill_diagonal(text, 0)
    ref_lines, hyp_lines, uem_lines, ref_words, hyp_words = [], [], [], [], []
    der_pairs, text_pairs = {}, {}
    for ref_index, reference in enumerate(samples):
        for hyp_index, hypothesis in enumerate(samples):
            if ref_index == hyp_index:
                continue
            session = f"pair{ref_index:02d}_{hyp_index:02d}"
            if reference["rttm"]:
                der_pairs[session] = (ref_index, hyp_index)
                for rows, output in ((reference["rttm"], ref_lines), (hypothesis["rttm"], hyp_lines)):
                    output.extend(" ".join([row[0], session, *row[2:]]) + "\n" for row in rows)
                uem_lines.append(f"{session} 1 0 {reference['duration']:.8f}\n")
            if any(str(row["words"]).strip() for row in reference["words"]):
                text_pairs[session] = (ref_index, hyp_index)
                ref_words.extend({**row, "session_id": session} for row in reference["words"])
                hyp_words.extend({**row, "session_id": session} for row in hypothesis["words"])
    batch.mkdir(parents=True, exist_ok=True)
    if der_pairs:
        for name, lines in (
            ("reference.rttm", ref_lines),
            ("hypothesis.rttm", hyp_lines),
            ("reference.uem", uem_lines),
        ):
            (batch / name).write_text("".join(lines))
        result = meeting_eval.score_der(
            batch / "reference.rttm", batch / "hypothesis.rttm", batch / "reference.uem", sorted(der_pairs)
        )["collar0_all"]["per_session"]
        for session, value in result.items():
            denominator = value["scored_speaker_time"]
            assert denominator > 0
            der[der_pairs[session]] = (
                sum(value[key] for key in ("missed_speaker_time", "falarm_speaker_time", "speaker_error_time"))
                / denominator
            )
    if text_pairs:
        result = frozen.score_text(ref_words, hyp_words, character=samples[0]["source"] != "ami_train")["per_session"]
        for session, value in result.items():
            assert value["length"] > 0
            text[text_pairs[session]] = value["cp_errors"] / value["length"]
    for filename in batch.iterdir():
        filename.unlink()
    batch.rmdir()
    return der, text


def main(args):
    started = time.monotonic()
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(
        os.environ.get(name) == "1"
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    )
    stopped = threading.Event()
    watcher = threading.Thread(target=training_guard, args=(args.host_job, stopped), daemon=True)
    watcher.start()
    manifest = args.input / "MANIFEST.sha256"
    assert manifest.read_bytes() == (args.frozen / "expected-MANIFEST.sha256").read_bytes()
    hashes = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        filename = args.input / name.lstrip("*")
        assert filename.resolve().is_relative_to(args.input.resolve())
        assert hashlib.sha256(filename.read_bytes()).hexdigest() == digest, name
        hashes[name] = digest
    frozen_hashes = {
        "rescore.py": "0bd9c93297790083fd41009ac991b68916113cf81d9e9b5d0644b13869548ac1",
        "text_metrics.py": "8ffb1232365af7cdf34c2884eaca734b32fd23c59cab115bf08dd202dd318d6f",
    }
    assert all(
        hashlib.sha256((args.frozen / name).read_bytes()).hexdigest() == digest
        for name, digest in frozen_hashes.items()
    )
    import sys

    sys.path.insert(0, str(args.frozen))
    import text_metrics
    from vibevoice_asr import meeting_eval

    meeting_eval.DER_SETTINGS = ((0.0, "all"),)
    r4 = load_module("r4_preflight", args.frozen / "r4_preflight.py")
    audio_durations = {
        row["id"]: float(row["audio_length"])
        for row in (json.loads(line) for line in (args.input / "selected.jsonl").read_text().splitlines())
    }
    records, groups = [], defaultdict(list)
    for shard in range(8):
        cached = {}
        for record in json.loads((args.input / f"scored-{shard}.json").read_text()):
            source = record["source"]
            if source not in cached:
                folder = args.input / f"score-{shard}" / source
                cached[source] = (
                    grouped_rows(folder / "hypothesis.normalized.seglst.json"),
                    grouped_rttm(folder / "hypothesis.rttm"),
                )
            words, rttm = cached[source]
            item = {
                **record,
                "words": words[record["score_id"]],
                "rttm": rttm[record["score_id"]],
                "duration": audio_durations[record["id"]],
            }
            records.append(item)
            groups[item["id"]].append(item)
    assert len(records) == 4950 and len(groups) == 150 and all(len(group) == 33 for group in groups.values())
    save(
        args.output / "input-validation.json",
        {
            "pst": stamp(),
            "hashes": hashes,
            "records": len(records),
            "windows": len(groups),
            "frozen_scorer_sha256": frozen_hashes,
        },
    )
    selections = []
    matrices = []
    for index, (window, group) in enumerate(sorted(groups.items())):
        cache = args.output / "completed-windows" / f"{index:03d}.json"
        if cache.exists():
            previous = json.loads(cache.read_text())
            assert previous["id"] == window and previous["input_hashes"] == hashes
            selections.extend(previous["selections"])
            matrices.extend(previous["matrices"])
            continue
        selection_start, matrix_start = len(selections), len(matrices)
        greedy = next(record for record in group if record["temperature"] == 0)
        assert all(record["empty_reference"] == greedy["empty_reference"] for record in group)
        for temperature in (1.0, 1.2):
            all_samples = sorted(
                [record for record in group if record["temperature"] == temperature],
                key=lambda record: record["candidate"],
            )
            assert len(all_samples) == 16
            valid = [sample for sample in all_samples if sample["valid"]]
            assert valid, "无有效候选：必须明确制定fallback，不能静默丢窗"
            der, text = pairwise(valid, args.output / "working", text_metrics, meeting_eval)
            matrices.append(
                {
                    "id": window,
                    "temperature": temperature,
                    "candidates": [sample["candidate"] for sample in valid],
                    "der": [[float(value) if np.isfinite(value) else None for value in row] for row in der],
                    "text": [[float(value) if np.isfinite(value) else None for value in row] for row in text],
                }
            )
            for count in (4, 8, 16):
                indices = [position for position, sample in enumerate(valid) if sample in all_samples[:count]]
                if not indices:
                    for variant in ("MBR-DER", "MBR-joint", "oracle-DER", "oracle-joint"):
                        selections.append(failed_selection(greedy, temperature, count, variant, r4))
                    continue
                samples = [valid[position] for position in indices]
                subset = np.ix_(indices, indices)
                for variant in ("MBR-DER", "MBR-joint", "oracle-DER", "oracle-joint"):
                    risks = None
                    if variant.startswith("MBR"):
                        selected, risks = choose_mbr(der[subset], text[subset], variant == "MBR-joint")
                    elif greedy["empty_reference"]:
                        # 没有参考的窗仍做 MBR，oracle 无定义；最早候选仅作覆盖占位，不计指标。
                        selected = 0
                    else:
                        utilities = [r4.vector(sample) for sample in samples]
                        rates = [
                            value[0] / value[1] + (value[2] / value[3] if variant == "oracle-joint" else 0)
                            if value[1] > 0 and value[3] > 0
                            else 0
                            for value in utilities
                        ]
                        selected = int(np.argmin(rates))
                    chosen = samples[selected]
                    selections.append(
                        {
                            "id": window,
                            "source": greedy["source"],
                            "session": greedy["session"],
                            "temperature": temperature,
                            "n": count,
                            "variant": variant,
                            "candidate": chosen["candidate"],
                            "valid_candidates": len(samples),
                            "risk": risks,
                            "empty_reference": greedy["empty_reference"],
                            "greedy_vector": evaluation_vector(greedy, r4),
                            "selected_vector": evaluation_vector(chosen, r4),
                        }
                    )
        save(
            cache,
            {
                "id": window,
                "input_hashes": hashes,
                "selections": selections[selection_start:],
                "matrices": matrices[matrix_start:],
            },
        )
        if (index + 1) % 5 == 0:
            save(
                args.output / "progress.json",
                {
                    "pst": stamp(),
                    "windows": index + 1,
                    "total": len(groups),
                    "wall_seconds": time.monotonic() - started,
                },
            )
            print(stamp(), "windows", index + 1, "wall", time.monotonic() - started, flush=True)
    save(args.output / "pairwise-matrices.json", matrices)
    save(args.output / "selections.json", selections)
    metrics = []
    for temperature in (1.0, 1.2):
        for count in (4, 8, 16):
            for variant in ("MBR-DER", "MBR-joint", "oracle-DER", "oracle-joint"):
                for source in ("overall", "ami_train", "aishell4_train", "alimeeting_train"):
                    selected = [
                        row
                        for row in selections
                        if row["temperature"] == temperature
                        and row["n"] == count
                        and row["variant"] == variant
                        and (source == "overall" or row["source"] == source)
                    ]
                    selected, coverage = selection_coverage(selected)
                    pairs = [
                        (
                            (row["source"], row["session"]),
                            np.asarray(row["greedy_vector"]),
                            np.asarray(row["selected_vector"]),
                        )
                        for row in selected
                    ]
                    metrics.append(
                        {
                            "temperature": temperature,
                            "n": count,
                            "variant": variant,
                            "source": source,
                            **coverage,
                            "vs_greedy": r4.compare(pairs, source == "overall"),
                        }
                    )
                    if variant.startswith("MBR"):
                        oracle = "oracle-joint" if variant == "MBR-joint" else "oracle-DER"
                        oracle_rows = {
                            row["id"]: row
                            for row in selections
                            if row["temperature"] == temperature and row["n"] == count and row["variant"] == oracle
                        }
                        metrics[-1]["vs_oracle"] = r4.compare(
                            [
                                (
                                    (row["source"], row["session"]),
                                    np.asarray(oracle_rows[row["id"]]["selected_vector"]),
                                    np.asarray(row["selected_vector"]),
                                )
                                for row in selected
                            ],
                            source == "overall",
                        )
    save(args.output / "metrics.json", metrics)
    gates = []
    for temperature in (1.0, 1.2):
        for count in (4, 8, 16):
            for variant in ("MBR-DER", "MBR-joint"):
                rows = [
                    row
                    for row in metrics
                    if row["temperature"] == temperature and row["n"] == count and row["variant"] == variant
                ]
                aggregate = next(row for row in rows if row["source"] == "overall")
                guards = {
                    row["source"]: row["vs_greedy"]["cp"]["gain_percent"] for row in rows if row["source"] != "overall"
                }
                gates.append(
                    {
                        "temperature": temperature,
                        "n": count,
                        "variant": variant,
                        "full_coverage_evaluable": aggregate["full_coverage_evaluable"],
                        "status": "可评" if aggregate["full_coverage_evaluable"] else "全覆盖不可评；仅子集敏感性",
                        "missing_windows": aggregate["missing_windows"],
                        "DER_gain_at_least_3pct": bool(aggregate["vs_greedy"]["DER"]["gain_percent"] >= 3),
                        "text_gain_percent": guards,
                        "three_text_guards": all(value >= -1 for value in guards.values()),
                        "pass": bool(
                            aggregate["vs_greedy"]["DER"]["gain_percent"] >= 3
                            and all(value >= -1 for value in guards.values())
                        )
                        if aggregate["full_coverage_evaluable"]
                        else None,
                    }
                )
    save(args.output / "gates.json", gates)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(
        args.output / "resources.json",
        {
            "pst": stamp(),
            "wall_seconds": time.monotonic() - started,
            "CPU_seconds": usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime,
            "GPU_hours": 0,
            "nice": os.nice(0),
            "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
            "host_job": args.host_job,
            "concurrency": 1,
        },
    )
    stopped.set()
    print(stamp(), "D1_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host-job", required=True)
    main(parser.parse_args())
