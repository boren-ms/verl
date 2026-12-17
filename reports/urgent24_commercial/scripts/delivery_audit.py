import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf

root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
schemes = {"A": ("freeze.json", ["seed1", "seed2"]), "B": ("freeze_ghost.json", ["ghost_seed1", "ghost_seed2"])}
receipt = {"time_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(), "plans": {}, "files": {}}
public_ids = {row["id"] for row in json.loads((root / "noise_official/candidate_statistics.json").read_text())}
for scheme, (freeze_name, other_names) in schemes.items():
    frozen = json.loads((root / freeze_name).read_text())
    if not frozen["frozen"]:
        raise ValueError("配置未冻结")
    expected = frozen["knobs"]
    for name in [frozen["selected"]["name"], *other_names]:
        plan = root / "plans" / name
        knobs = json.loads((plan / "knobs.json").read_text())
        if knobs != expected:
            raise ValueError("冻结参数与计划不符：" + name)
        audit = json.loads((root / "renders" / name / "audit.json").read_text())
        if audit["status"] != "complete" or audit["completed"] != 1000:
            raise ValueError("渲染未完成：" + name)
        selections = json.loads((plan / "noise_selection.json").read_text())
        if scheme == "A" and any(row["candidate_id"] not in public_ids for row in selections):
            raise ValueError("方案A混入未准入公开池的音频：" + name)
        receipt["plans"][name] = {
            "scheme": scheme,
            "knobs_match_freeze": True,
            "meta_sha256": hashlib.sha256((plan / "meta.tsv").read_bytes()).hexdigest(),
            "noise_selection_sha256": hashlib.sha256((plan / "noise_selection.json").read_bytes()).hexdigest(),
        }
ghost_candidates = {row["id"]: row for row in json.loads((root / "noise_ghost/candidate_statistics.json").read_text())}
noesc_selection = json.loads((root / "plans/ghost_noesc/noise_selection.json").read_text())
if any(ghost_candidates[row["candidate_id"]].get("source") == "esc50" for row in noesc_selection):
    raise ValueError("去esc50计划含esc50")
if (
    json.loads((root / "plans/ghost_noesc/knobs.json").read_text())
    != json.loads((root / "freeze_ghost.json").read_text())["knobs"]
):
    raise ValueError("去esc50消融擅自改变冻结参数")
receipt["noesc_removed_verified"] = True
paths = [
    root / name
    for name in [
        "acceptance.json",
        "acceptance.md",
        "acceptance_ghost.json",
        "acceptance_ghost.md",
        "acceptance_noesc.json",
        "acceptance_noesc.md",
        "freeze.json",
        "freeze_ghost.json",
        "ghost_signal_audit.json",
        "ghost_audio.package.json",
    ]
]
for path in paths:
    payload = path.read_bytes()
    uri = prefix + str(path.relative_to(root))
    with bf.BlobFile(uri, "rb") as stream:
        remote_payload = stream.read()
    digest = hashlib.sha256(payload).hexdigest()
    if hashlib.sha256(remote_payload).hexdigest() != digest:
        raise ValueError("Azure回读摘要不符：" + uri)
    receipt["files"][str(path.relative_to(root))] = {
        "sha256": digest,
        "bytes": len(payload),
        "azure_readback_sha256_matches": True,
    }
path = root / "delivery_audit.json"
path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
bf.copy(str(path), prefix + path.name, overwrite=True)
print(
    json.dumps(
        {
            "verified_plans": len(receipt["plans"]),
            "azure_readbacks": len(receipt["files"]),
            "noesc_removed_verified": True,
        }
    ),
    flush=True,
)
