"""本轮六组覆盖定义，以及只有完整结果才能发布的核验。"""

import json
from collections import defaultdict
from pathlib import Path

RUN = "retry5g_20261216"
ROOT = Path("/tmp/ls_urgent_sim/step1") / RUN
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/" + RUN
IDENTIFIER = "ls-urgent-step1-seed-" + RUN
EXPERIMENT = "ls_urgent_sim_step1_seed_" + RUN
SOURCES = {
    "ls_test_clean_original": 2620,
    "ls_test_clean_seed0": 2620,
    "ls_test_clean_seed1": 2620,
    "ls_test_other_original": 2939,
    "ls_test_other_seed0": 2939,
    "ls_test_other_seed1": 2939,
}


def verify_results(path, expected):
    seen = defaultdict(set)
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    for row in rows:
        source = row["asr_data_source"]
        detail = row["asr_detail"]
        detail = json.loads(detail) if isinstance(detail, str) else detail
        identifier = str(detail["extra_info"]["id"])
        if source not in expected or identifier in seen[source]:
            raise ValueError(f"多余source或重复id: {source}/{identifier}")
        if not isinstance(row["n_ref"], int) or row["n_ref"] <= 0:
            raise ValueError("无效n_ref")
        if not isinstance(row["n_err"], int) or row["n_err"] < 0:
            raise ValueError("无效n_err")
        if not isinstance(row["gts"], str) or not row["gts"].strip():
            raise ValueError("缺少reference")
        seen[source].add(identifier)
    if dict(seen) != expected:
        raise ValueError("逐句覆盖不完整，禁止发布或报告WER")
    return rows
