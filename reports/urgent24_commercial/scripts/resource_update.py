import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf

parser = argparse.ArgumentParser()
parser.add_argument("--final", action="store_true")
args = parser.parse_args()
root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
clock_path = root / "gpu_clock.json"
clock = json.loads(clock_path.read_text())
accounting_path = root / "resource_accounting.json"
accounting = json.loads(accounting_path.read_text())
timings = {}
for name in bf.listdir(prefix + "logs/"):
    if not name.endswith(".timing.json"):
        continue
    with bf.BlobFile(prefix + "logs/" + name) as stream:
        record = json.load(stream)
    timings[record["job"]] = record
if args.final:
    pool = json.loads((root / "pool_final_paused.json").read_text())[0]
    if pool["spec"]["pause"] is not True or pool["status"]["existing_pods"] != 0:
        raise ValueError("必须确认专用pool已暂停且0 pods才能结算。")
    clock.setdefault("end_unix", time.time())
    clock.setdefault("end_pst", datetime.now(ZoneInfo("America/Los_Angeles")).isoformat())
    clock_path.write_text(json.dumps(clock, ensure_ascii=False, indent=2))
    accounting.update(gpu_pool_resumed=False, gpu_pool_spec_pause=True, gpu_pool_existing_pods=0)
end = clock.get("end_unix", time.time())
upper_bound = clock["gpu_count"] * (end - clock["start_unix"]) / 3600
if upper_bound > clock["budget_gpu_hours"]:
    raise ValueError("GPU总上界超预算，先报告。")
accounting.update(
    phase="A/B及去esc50解码完成、专用pool已暂停" if args.final else "A三版完成，B按预注册dev校准中",
    time_pst=datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
    gpu_budget_hours=clock["budget_gpu_hours"],
    gpu_clock=clock,
    gpu_hours_upper_bound=upper_bound,
    gpu_hours=upper_bound if args.final else None,
    ray_gpu_hours=sum(row["allocated_gpu_hours"] for row in timings.values()),
    completed_ray_jobs=list(timings.values()),
    failed_ray_jobs=[row for row in timings.values() if row.get("status") == "FAILED"],
    gpu_hours_definition="从resume请求至观察到paused且0 pods的8卡墙钟保守上界，包含失败、空档和归档。",
)
accounting_path.write_text(json.dumps(accounting, ensure_ascii=False, indent=2))
bf.copy(str(accounting_path), prefix + "resource_accounting.json", overwrite=True)
bf.copy(str(clock_path), prefix + "gpu_clock.json", overwrite=True)
print(
    json.dumps(
        {key: accounting[key] for key in ["phase", "gpu_hours_upper_bound", "ray_gpu_hours"]}, ensure_ascii=False
    )
)
