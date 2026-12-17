import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

import blobfile as bf
import numpy as np

from recipe.phimm.tools.urgent24_commercial_noise import METRICS
from recipe.phimm.tools.urgent24_commercial_plan import match_noise
from recipe.phimm.tools.urgent24_simulate import read_meta, write_json

root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
candidates = json.loads((root / "noise_ghost/candidate_statistics.json").read_text())
targets = json.loads((root / "noise_ghost/official_statistics_weighted.json").read_text())
by_id = {row["id"]: row for row in candidates}
noesc = [row for row in candidates if row.get("source") != "esc50"]
destination = root / "noise_ghost_noesc"
destination.mkdir(exist_ok=True)
write_json(destination / "candidate_statistics.json", noesc)
write_json(destination / "official_statistics_weighted.json", targets)
full_match = match_noise(targets, candidates)
noesc_match = match_noise(targets, noesc)
meta = read_meta(Path("/tmp/urgent24_offset_task/meta.tsv"))


def source_name(identifier):
    record = by_id[identifier]
    return (
        record["source"]
        if identifier.startswith("ghost_")
        else "FSD50K"
        if identifier.startswith("fsd50k_")
        else "BUT ReverbDB"
    )


summary = {
    "candidates_by_source": dict(Counter(source_name(row["id"]) for row in candidates)),
    "first_neighbor_mean_squared_distance": float(
        np.mean([row[0]["distance"] for row in full_match["matches"].values()])
    ),
    "noesc_first_neighbor_mean_squared_distance": float(
        np.mean([row[0]["distance"] for row in noesc_match["matches"].values()])
    ),
    "internal_category_note": (
        "内部chunk缺语义标签，category统一为urban只是共同SNR偏移的路由标签，"
        "不声称其语义全是城市；选择完全依赖五项信号统计。"
    ),
    "plans": {},
}
for plan in sorted((root / "plans").glob("ghost*")):
    selection_file = plan / "noise_selection.json"
    if not selection_file.exists():
        continue
    selections = json.loads(selection_file.read_text())
    selected = {row["official_uid"]: row["candidate_id"] for row in selections}
    weighted_sources = Counter(source_name(selected[row["noise_uid"]]) for row in meta)
    unique_sources = Counter(source_name(identifier) for identifier in set(selected.values()))
    matched = json.loads((plan / "matched_statistics/matched_statistics_weighted.json").read_text())
    metrics = {}
    for family in sorted({row["source_family"] for row in targets}):
        positions = [index for index, row in enumerate(targets) if row["source_family"] == family]
        metrics[family] = {
            field: {
                "official_mean": float(np.mean([targets[index][field] for index in positions])),
                "matched_mean": float(np.mean([matched[index][field] for index in positions])),
            }
            for field in METRICS
        }
    summary["plans"][plan.name] = {
        "weighted_sources": dict(weighted_sources),
        "unique_sources": dict(unique_sources),
        "esc50_fraction": weighted_sources["esc50"] / len(meta),
        "metrics": metrics,
    }
write_json(root / "ghost_signal_audit.json", summary)
for source in [
    root / "ghost_signal_audit.json",
    destination / "candidate_statistics.json",
    destination / "official_statistics_weighted.json",
]:
    bf.copy(str(source), prefix + str(source.relative_to(root)), overwrite=True)
archive = root / "ghost_audio.tar"
if not archive.exists():
    with tarfile.open(archive, "w") as stream:
        stream.add(root / "noise_ghost/audio", arcname="noise_ghost/audio")
    bf.copy(str(archive), prefix + archive.name, overwrite=True)
with archive.open("rb") as stream:
    receipt = {
        "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        "bytes": archive.stat().st_size,
        "archive": archive.name,
    }
write_json(root / "ghost_audio.package.json", receipt)
bf.copy(str(root / "ghost_audio.package.json"), prefix + "ghost_audio.package.json", overwrite=True)
print(json.dumps(summary, ensure_ascii=False), flush=True)
