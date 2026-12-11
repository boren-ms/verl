"""Persist E8 job receipts and small analysis artifacts outside GPU pods."""

import argparse
import json
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import blobfile as bf

DESTINATION = "az://orngwus2cresco/data/boren/outputs/v2611_eval/longform-e8-s1400-20261211/provenance"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(90, 120, 180))
    parser.add_argument("--suffix", default="-r1")
    parser.add_argument("--logs", action="store_true")
    args = parser.parse_args()
    root = Path("/root/longform/r4")
    root.mkdir(parents=True, exist_ok=True)
    if args.seconds:
        experiment = f"longform-v2d-eurs-s1400-e8-h0-merge{args.seconds}s"
        job = f"{experiment}{args.suffix}"
        with urllib.request.urlopen(f"http://127.0.0.1:8265/api/jobs/{job}") as stream:
            receipt = json.load(stream)
        receipt["observed_at"] = datetime.now(timezone.utc).isoformat()
        receipt["source_snapshot_at_collection"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        receipt["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used", "--format=csv,noheader"], text=True
        )
        (root / f"job_{args.seconds}s.json").write_text(json.dumps(receipt, indent=2))
        with urllib.request.urlopen(f"http://127.0.0.1:8265/api/jobs/{experiment}") as stream:
            initial = json.load(stream)
        (root / f"job_initial_{args.seconds}s.json").write_text(json.dumps(initial, indent=2))
        run_root = Path("/root/checkpoints/v2611_eval") / experiment
        for source, target in (
            (run_root / "effective_config.yaml", root / f"actual_effective_{args.seconds}s.yaml"),
            (run_root / "val_data_gen/0.metrics.json", root / f"metrics_{args.seconds}s.json"),
        ):
            if source.exists():
                shutil.copyfile(source, target)
        if args.logs:
            log = subprocess.run(["ray", "job", "logs", job], capture_output=True, text=True, check=True)
            (root / f"job_{args.seconds}s.log").write_text(log.stdout)
        print(json.dumps({key: receipt.get(key) for key in ("submission_id", "status", "start_time", "end_time")}))
    for path in root.iterdir():
        if path.is_file() and path.suffix in (".json", ".yaml", ".log", ".sha256"):
            bf.copy(str(path), f"{DESTINATION}/{path.name}", overwrite=True)
    for seconds in (90, 120, 180):
        path = root / f"merge{seconds}s/preparation.json"
        if path.exists():
            bf.copy(str(path), f"{DESTINATION}/preparation_{seconds}s.json", overwrite=True)
    print(DESTINATION)


if __name__ == "__main__":
    main()
