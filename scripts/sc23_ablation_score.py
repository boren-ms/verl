"""研究线：远程受限并发重算固定 checkpoint 的逐条错误分解。"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import blobfile as bf
from kaldialign import edit_distance

from recipe.phimm.agentic.scoring import CORAAL_SUBSETS, aggregate_error_rates, coraal_subset
from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.tools.openlong_rescore import score_saved_row
from recipe.phimm.utils.open_asr_normalizer.eval_utils import normalize_for_wer


SOURCES = ("earnings21", "earnings22", "coraal", "es_mls", "urgent2024", "zh_aishell1")
COUNT_KEYS = ("n_err", "n_ref", "n_del", "n_sub", "n_ins")


def score(item):
    source, line = item
    saved = json.loads(line)
    detail = saved["asr_detail"]
    detail = json.loads(detail) if isinstance(detail, str) else detail
    result = score_saved_row((source, line))
    if not all(key in result for key in COUNT_KEYS):
        hypothesis = get_hyp_text(saved["output"] or "", version=2609)
        if source == "es_mls":
            hypothesis, reference = normalize_for_wer(hypothesis, saved["gts"], lang="es")
            counts = edit_distance(reference.split(), hypothesis.split())
            counts = {"n_err": counts["total"], "n_ref": max(len(reference.split()), 1),
                      "n_del": counts["del"], "n_sub": counts["sub"], "n_ins": counts["ins"]}
        else:
            assert source in ("earnings21", "earnings22", "coraal", "urgent2024"), source
            counts = measure_openasr_en_wer(hypothesis, saved["gts"])
        assert counts["n_err"] == result["n_err"] and counts["n_ref"] == result["n_ref"]
        result.update({key: counts[key] for key in COUNT_KEYS})
    assert result["n_err"] == result["n_del"] + result["n_sub"] + result["n_ins"]
    extra = detail.get("extra_info", {})
    return {"id": extra.get("id") or extra.get("parent_audio_path"), "subset": coraal_subset(detail),
            "reference_sha256": hashlib.sha256(saved["gts"].encode()).hexdigest(),
            **{key: result[key] for key in COUNT_KEYS}}


def rates(rows):
    counts = {key: sum(row[key] for row in rows) for key in COUNT_KEYS}
    assert counts["n_ref"] > 0
    return {"rows": len(rows), "counts": counts,
            "rates": {key: counts[key] / counts["n_ref"] for key in COUNT_KEYS if key != "n_ref"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-openlong", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reused = json.loads(args.reuse_openlong.read_text()) if args.reuse_openlong else {}
    all_rows = {}
    datasets = {}
    receipts = []
    for source in SOURCES:
        uri = args.template.format(corpus=source)
        if source in reused:
            rows = reused[source]
            receipts.append({"dataset": source, "uri": uri, "reused_counts": str(args.reuse_openlong),
                             "reused_sha256": hashlib.sha256(args.reuse_openlong.read_bytes()).hexdigest()})
        else:
            with bf.BlobFile(uri, "rb") as stream:
                raw = stream.read()
            receipts.append({"dataset": source, "uri": uri, "bytes": len(raw),
                             "sha256": hashlib.sha256(raw).hexdigest()})
            checkpoint = args.output / (source + "-checkpoint.jsonl")
            rows = list(map(json.loads, checkpoint.read_text().splitlines())) if checkpoint.exists() else []
            lines = raw.decode().splitlines()
            with checkpoint.open("a") as stream, ProcessPoolExecutor(max_workers=2) as executor:
                for row in executor.map(score, ((source, line) for line in lines[len(rows):]), chunksize=1):
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
            assert len(rows) == len(lines)
        assert all(row["n_err"] == row["n_del"] + row["n_sub"] + row["n_ins"] for row in rows)
        all_rows[source] = rows
        datasets[source] = rates(rows)
        datasets[source]["metric"] = "CER" if source == "zh_aishell1" else "WER"
        print(json.dumps({"数据集": source, **datasets[source]}, ensure_ascii=False), flush=True)
    subsets = defaultdict(list)
    for row in all_rows["coraal"]:
        subsets[row["subset"]].append(row)
    assert set(subsets) == set(CORAAL_SUBSETS)
    datasets["coraal"]["pooled_rates"] = datasets["coraal"]["rates"]
    datasets["coraal"]["subsets"] = {name: rates(rows) for name, rows in subsets.items()}
    datasets["coraal"]["rates"] = {
        key: sum(rates(rows)["rates"][key] for rows in subsets.values()) / 8
        for key in datasets["coraal"]["rates"]}
    groups = {"openlong_macro": SOURCES[:3], "short_wer_macro": ("es_mls", "urgent2024"),
              "all_wer_macro": SOURCES[:5]}
    macros = {name: {key: sum(datasets[source]["rates"][key] for source in members) / len(members)
                     for key in datasets[members[0]]["rates"]} for name, members in groups.items()}
    sources = [source for source, rows in all_rows.items() for row in rows]
    extras = {key: [row[key] for rows in all_rows.values() for row in rows] for key in COUNT_KEYS}
    extras["asr_detail"] = [{"extra_info": {"id": row["id"]}} for rows in all_rows.values() for row in rows]
    metrics = aggregate_error_rates(sources, extras)
    assert abs(metrics["val-core/openlong/macro_p_err/mean@1"] - macros["openlong_macro"]["n_err"]) < 1e-12
    summary = {"研究线": "sc23-ablation", "datasets": datasets, "macros": macros, "files": receipts,
               "metrics": metrics, "说明": "比例值；CORAAL为八子集macro，中文CER单列，不混入WER宏均值"}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (args.output / "per-recording.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
