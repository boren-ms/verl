import json
from pathlib import Path

import blobfile as bf

root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
files = [
    root / "fsd_official/manifest.json",
    root / "fsd_official/ATTRIBUTION.md",
    root / "effective_eval.yaml",
    root / "materialize_final.log",
    root / "tests_commercial_pipeline_v2.log",
    root / "signal_pool.log",
    root / "signal_match.log",
]
for directory in ["noise_official", "noise_ghost", "noise_ghost_noesc", "plans", "rir"]:
    files.extend(
        path for path in (root / directory).rglob("*") if path.is_file() and path.suffix in [".json", ".png", ".scp"]
    )
for path in files:
    if path.exists():
        bf.copy(str(path), prefix + str(path.relative_to(root)), overwrite=True)
print(json.dumps({"archived_files": len(files)}), flush=True)
