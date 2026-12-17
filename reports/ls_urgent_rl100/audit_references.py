"""研究线：量化参考写法冲突，并用冻结seed解码在CPU复核scorer。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.reward.asr_metrics import measure
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.tn import TN_DICT
from reports.ls_urgent_rl100.prepare import now, write_json
from reports.ls_urgent_rl100.seed_gate import verify_seed


def main(evidence, seed_results):
    training = [json.loads(line) for line in (evidence / "manifests/train.jsonl").read_text().splitlines()]
    identity_errors, identity_refs, modern_errors, modern_refs = 0, 0, 0, 0
    uppercase, legacy_conflicts = 0, 0
    for row in training:
        reference = row["text"]
        uppercase += reference.isupper()
        legacy_conflicts += TN_DICT["openasr_en_legacy"](reference) != TN_DICT["openasr_en"](reference)
        identity = measure(reference.lower(), reference, text_norm="identity")
        modern = measure_openasr_en_wer(reference.lower(), reference)
        identity_errors += identity.edit_distance()
        identity_refs += identity.n_ref
        modern_errors += modern["n_err"]
        modern_refs += modern["n_ref"]
    counts = defaultdict(lambda: {"count": 0, "n_err": 0, "n_ref": 0, "stored_n_err": 0, "stored_n_ref": 0})
    for line in seed_results.open():
        row = json.loads(line)
        source = row["asr_data_source"]
        actual = measure_openasr_en_wer(get_hyp_text(row["output"], version=2609), row["gts"])
        group = counts[source]
        group["count"] += 1
        for key in ("n_err", "n_ref"):
            group[key] += actual[key]
            group["stored_" + key] += row[key]
    for source, group in counts.items():
        assert group["n_err"] == group["stored_n_err"], source
        assert group["n_ref"] == group["stored_n_ref"], source
        group["wer"] = group["n_err"] / group["n_ref"]
    metrics = {"val-core/" + source + "/p_err/mean@1": group["wer"] for source, group in counts.items()}
    alignment = verify_seed(metrics, 0.005)
    report = {
        "line": "研究线", "observed_pst": now(), "training_rows": len(training),
        "uppercase_reference_rows": uppercase,
        "legacy_vs_current_normalized_reference_conflicts": legacy_conflicts,
        "case_only_counterfactual": {
            "description": "将原参考仅转小写作为假设预测，不是实际训练模型输出；量化identity对写法的敏感性",
            "identity_n_err": identity_errors, "identity_n_ref": identity_refs,
            "identity_wer": identity_errors / identity_refs,
            "current_eval_n_err": modern_errors, "current_eval_n_ref": modern_refs,
            "current_eval_wer": modern_errors / modern_refs,
        },
        "seed_saved_decodes_cpu_rescore": dict(counts), "seed_clean_alignment": alignment,
        "new_seed_gpu_decode_complete": False,
    }
    write_json(evidence / "reference_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--seed-results", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.evidence, arguments.seed_results)
