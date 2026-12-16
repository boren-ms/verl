import argparse
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf

from recipe.phimm.tools.urgent24_simulate import read_meta
from recipe.phimm.tools.urgent24_wer_report import aggregate, load_results

parser = argparse.ArgumentParser()
parser.add_argument("--propose", action="store_true")
args = parser.parse_args()
root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim"
meta = read_meta(root / "meta.tsv")
holdout = json.loads((root / "holdout.json").read_text())
dev_ids = set(holdout["partitions"]["dev"])
dev_meta = [row for row in meta if row["id"] in dev_ids]
official = []
for index in [1, 2, 3]:
    target = root / ("A" + str(index) + ".jsonl")
    if not target.exists():
        bf.copy(prefix + "/results/" + target.name, str(target))
    official.append(aggregate(load_results(target, meta, "urgent2024"), dev_meta)["overall"]["wer"])
average = statistics.mean(official)
settings = [("ghost_zero", 0.0), ("ghost_minus3", -3.0)]
proposal_path = root / "ghost_proposal.json"
if not args.propose:
    proposal = json.loads(proposal_path.read_text())
    settings.append(("ghost_interpolated", proposal["offset_db"]))
candidates = []
for name, offset in settings:
    results = load_results(root / "results" / (name + "_dev.jsonl"), dev_meta, "urgent2024")
    value = aggregate(results, dev_meta)["overall"]["wer"]
    candidates.append(
        {"name": name, "offset_db": offset, "A": average, "B": value, "gain_1_minus_B_over_A": 1 - value / average}
    )
if args.propose:
    first, second = candidates
    denominator = second["B"] - first["B"]
    offset = (
        first["offset_db"] + (average - first["B"]) * (second["offset_db"] - first["offset_db"]) / denominator
        if denominator
        else -1.5
    )
    offset = round(min(2.0, max(-8.0, offset)), 1)
    if offset in [row["offset_db"] for row in candidates]:
        offset -= 0.1
    result = {
        "offset_db": offset,
        "dev_candidates": candidates,
        "policy": "仅dev两点线性插值/外推至A_dev，边界[-8,+2]dB，保留一位小数；不看test。",
    }
    proposal_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    bf.copy(str(proposal_path), prefix + "/commercial/ghost_proposal.json", overwrite=True)
else:
    chosen = min(
        candidates, key=lambda row: (abs(row["gain_1_minus_B_over_A"]), abs(row["offset_db"]), -row["offset_db"])
    )
    result = {
        "frozen": True,
        "scheme": "B",
        "time_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "selected": chosen,
        "candidates": candidates,
        "test_candidates_decoded": False,
        "selection_policy": "三次dev后，最小化abs(1-B/A_dev)；同值优先小绝对偏移，再大偏移。",
        "preregister_sha256": hashlib.sha256((root / "ghost_preregister.json").read_bytes()).hexdigest(),
        "holdout_sha256": hashlib.sha256((root / "holdout.json").read_bytes()).hexdigest(),
        "knobs": {
            "category_weights": {},
            "late_gain": 1.0,
            "snr_offsets": dict.fromkeys(["crowd", "transport", "urban", "indoor", "nature"], chosen["offset_db"]),
        },
    }
    target = root / "freeze_ghost.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    bf.copy(str(target), prefix + "/commercial/freeze_ghost.json", overwrite=True)
print(json.dumps(result, ensure_ascii=False), flush=True)
