import hashlib
import json
from collections import Counter, defaultdict

import blobfile as bf
from run import META, PREFIX, ROOT, family, now, upload

from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, read_meta, write_json

rows = read_meta(META)
identifiers = {row["id"] for row in rows}
folds = json.loads((ROOT / "folds.json").read_text())["folds"]
combined = [identifier for fold in folds for identifier in fold]
if set(combined) != identifiers or len(combined) != len(identifiers):
    raise ValueError("3折不是唯一完整分区")
fold_by_id = {identifier: index for index, fold in enumerate(folds) for identifier in fold}
strata = defaultdict(lambda: [0, 0, 0])
for row in rows:
    key = (
        augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"],
        row["rir_uid"] != "none",
        row["fs"],
        family(row),
    )
    strata[key][fold_by_id[row["id"]]] += 1
if any(max(counts) - min(counts) > 1 for counts in strata.values()):
    raise ValueError("分层不平衡")
frozen = json.loads((ROOT / "freeze.json").read_text())
for filename in ["resource_accounting.json", "pool_final_paused.json", "gpu_clock.json"]:
    bf.copy(PREFIX + "/" + filename, str(ROOT / filename), overwrite=True)
accounting = json.loads((ROOT / "resource_accounting.json").read_text())
paused = json.loads((ROOT / "pool_final_paused.json").read_text())[0]
if accounting["gpu_hours_upper_bound"] > 8:
    raise ValueError("超出8 GPU h预算")
if len(accounting["ray_jobs"]) != 8 or any(
    row["status"] != "SUCCEEDED" or row["count"] != 1000 for row in accounting["ray_jobs"]
):
    raise ValueError("未完整记录8次各1000条的成功解码")
if paused["spec"]["pause"] is not True or paused["status"]["existing_pods"] != 0:
    raise ValueError("未暂停或仍有pod")
checks = []
for seed in range(3):
    name = "final_seed" + str(seed)
    plan = ROOT / "plans" / name
    knobs = json.loads((plan / "r2_knobs.json").read_text())
    if knobs["family_snr_offsets"] != frozen["offsets"] or knobs["late_gain"] != frozen["late_gain"]:
        raise ValueError("正式plan与冻结参数不一致")
    selected = json.loads((plan / "noise_selection.json").read_text())
    if any(not row["candidate_id"].startswith(("fsd50k_", "but_")) for row in selected):
        raise ValueError("混入非方案A的素材")
    checks.append({"name": name, "seed": knobs["seed"], "noise_unique": len(selected)})
grid_names = ["grid_m3", "grid_m15", "grid_zero", "grid_p15", "late07"]
selections = [json.loads((ROOT / "plans" / name / "noise_selection.json").read_text()) for name in grid_names]
if any(selection != selections[0] for selection in selections[1:]):
    raise ValueError("网格素材分配不是固定seed0")
readbacks = []
for filename in [
    "preregister.json",
    "folds.json",
    "freeze.json",
    "calibration.json",
    "acceptance.json",
    "report.md",
    "resource_accounting.json",
    "pool_final_paused.json",
    "gpu_clock.json",
    "grid_curves.png",
]:
    path = ROOT / filename
    local = hashlib.sha256(path.read_bytes()).hexdigest()
    with bf.BlobFile(PREFIX + "/" + filename, "rb") as stream:
        remote = hashlib.sha256(stream.read()).hexdigest()
    if local != remote:
        raise ValueError("Azure回读SHA不一致: " + filename)
    readbacks.append({"file": filename, "sha256": local, "azure_identical": True})
result = {
    "created_pst": now(),
    "fold_sizes": list(map(len, folds)),
    "folds_disjoint_complete": True,
    "strata_max_count_gap": max(max(counts) - min(counts) for counts in strata.values()),
    "noise_family_counts": dict(Counter(family(row) for row in rows)),
    "grid_seed0_selection_identical": True,
    "final_plan_matches_freeze": checks,
    "a_only_candidate_prefixes": True,
    "gpu_budget_passed": True,
    "eight_decodes_of_1000_complete": True,
    "pool_paused_zero_pods": True,
    "azure_readbacks": readbacks,
}
write_json(ROOT / "delivery_audit.json", result)
upload(ROOT / "delivery_audit.json")
print(json.dumps(result, ensure_ascii=False))
