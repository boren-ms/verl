import argparse
import hashlib
import json
import random
from collections import defaultdict

import blobfile as bf
import numpy as np

from scripts.e22_hard_segs.bridge_audit import BASELINE, detail, get_hyp_text, measure_openasr_en_wer, rows
from scripts.e22_hard_segs.bridge_run import WORK, publish

SUBMISSION = "e22-bridge-segments-20261215"


def prepare():
    parents = sorted((detail(row) for row in rows(BASELINE + "earnings22/0.jsonl")),
                     key=lambda info: info["extra_info"]["id"])
    chosen = random.Random("20261215:segment-bridge:parents").sample(parents, 16)
    wanted = {}
    for parent in chosen:
        identifier = parent["extra_info"]["id"]
        assert len(parent["asr_segments"]) == len(parent["segment_outputs"])
        positions = random.Random("20261215:segment-bridge:" + identifier).sample(range(len(parent["asr_segments"])), 3)
        for position in positions:
            path = parent["asr_segments"][position]["audio_path"]
            wanted[path] = {"id": identifier + ":seg" + str(position), "session_id": identifier,
                            "baseline_hypothesis": get_hyp_text([parent["segment_outputs"][position]], version=2609)}
    selected = []
    pattern = "az://orngwus2cresco/data/boren/data/Evaluation/OpenASR_long_seg_presegment_30s/earnings22/test-*/data_zip.jsonl"
    for path in sorted(bf.glob(pattern)):
        for row in rows(path):
            if row["audio_path"] in wanted:
                selected.append({**wanted.pop(row["audio_path"]), "audio_path": row["audio_path"], "text": row["text"],
                                 "source": "earnings22_bridge", "locale": "en", "audio_length": row["seg_end"] - row["seg_start"]})
    assert not wanted and len(selected) == 48
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sorted(selected, key=lambda row: row["id"]))
    path = WORK / "bridge-segments.jsonl"
    path.write_text(raw)
    publish(path)
    proof = {"parents": 16, "segments": 48, "audio_hours": sum(row["audio_length"] for row in selected) / 3600,
             "sha256": hashlib.sha256(raw.encode()).hexdigest(),
             "rule_zh": "按parent id排序，固定20261215:segment-bridge:parents抽16场；每场以20261215:segment-bridge:{id}抽3段；不按旧输出错误选择。",
             "limitation_zh": "预算内段级H0桥接代理，不是完整OpenLong录音WER，不能替代原全套step0桥接或据此关闭链路闸门。"}
    path = WORK / "bridge-segments-sample.json"
    path.write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    publish(path)
    print(json.dumps(proof, ensure_ascii=False), flush=True)


def analyze():
    candidates = {row["id"]: row for row in rows(WORK / "bridge-segments.jsonl")}
    outputs = list(rows("/root/checkpoints/v2611_eval/" + SUBMISSION + "/val_data_gen/e22_bridge_segment/0.jsonl"))
    assert len(outputs) == len(candidates) == 48
    groups = defaultdict(lambda: [0, 0, 0])
    totals = {label: defaultdict(int) for label in ("baseline", "candidate")}
    seen = set()
    for output in outputs:
        identifier = output["segment_id"]
        assert identifier not in seen
        seen.add(identifier)
        candidate = candidates[identifier]
        info = detail(output)
        assert info["reward_model"]["ground_truth"] == candidate["text"]
        assert info["asr_segments"][0]["audio_path"] == candidate["audio_path"]
        baseline = measure_openasr_en_wer(candidate["baseline_hypothesis"], candidate["text"])
        current = measure_openasr_en_wer(get_hyp_text(info["segment_outputs"], version=2609), candidate["text"])
        assert current["n_err"] == output["n_err"] and current["n_ref"] == output["n_ref"]
        for label, result in (("baseline", baseline), ("candidate", current)):
            for key in ("n_err", "n_ref", "n_sub", "n_del", "n_ins"):
                totals[label][key] += result[key]
        group = groups[candidate["session_id"]]
        group[0] += baseline["n_err"]
        group[1] += current["n_err"]
        group[2] += current["n_ref"]
    values = np.asarray(list(groups.values()))
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(2000):
        positions = rng.integers(0, len(values), len(values))
        a, b, _ = values[positions].sum(axis=0)
        gains.append(1 - b / a)
    for counts in totals.values():
        counts["wer"] = counts["n_err"] / counts["n_ref"]
    report = {"parents": len(groups), "segments": len(outputs), "totals": totals,
              "relative_gain": 1 - totals["candidate"]["wer"] / totals["baseline"]["wer"],
              "relative_gain_ci95": np.quantile(gains, [.025, .975]).tolist(), "bootstrap": 2000, "seed": 0,
              "limitation_zh": "同一当前scorer、按16场聚类配对；仅48段的H0链路代理，不是OpenLong整场指标，不能关闭全套桥接预检。"}
    path = WORK / "bridge-segments-audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    publish(path)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "analyze"))
    args = parser.parse_args()
    (prepare if args.action == "prepare" else analyze)()
