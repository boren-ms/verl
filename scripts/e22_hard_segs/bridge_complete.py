import datetime
import json
import time
from pathlib import Path

import blobfile as bf
from ray.job_submission import JobSubmissionClient

from scripts.e22_hard_segs.bridge_audit import bridge_audit
from scripts.e22_hard_segs.filter_selected import scorer_provenance

SUBMISSION = "e22-bridge-step0-filtered-20261215"
WORK = Path("/root/e22-pilot-filtered-bridge")
DESTINATION = "az://orngwus2cresco/data/boren/outputs/e22_hard_segs/stage2_filtered_bridge_20261215/"


def publish(path):
    bf.copy(str(path), DESTINATION + path.name, overwrite=True)


def main():
    WORK.mkdir(exist_ok=True)
    client = JobSubmissionClient("http://localhost:8265")
    while True:
        state = str(client.get_job_status(SUBMISSION)).lower().rsplit(".", 1)[-1]
        log = client.get_job_logs(SUBMISSION)
        (WORK / "step0.log").write_text(log)
        status = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "job": SUBMISSION, "status": state}
        (WORK / "status.json").write_text(json.dumps(status, indent=2))
        print(json.dumps(status), "日志字节", len(log.encode()), flush=True)
        print("\n".join(line[:400] for line in log.splitlines()[-2:]), flush=True)
        if state in ("failed", "stopped"):
            publish(WORK / "step0.log")
            publish(WORK / "status.json")
            raise RuntimeError("桥接失败，禁止开训")
        if state == "succeeded":
            break
        time.sleep(60)
    root = Path("/root/checkpoints/v2611_eval") / SUBMISSION
    effective = WORK / "effective_config.yaml"
    effective.write_bytes((root / "effective_config.yaml").read_bytes())
    (WORK / "scorer-provenance.json").write_text(json.dumps(scorer_provenance(), indent=2))
    for path in WORK.glob("*"):
        if path.is_file():
            publish(path)
    report = bridge_audit(root / "val_data_gen", WORK, publish, include_metadata=False)
    gains = {source: result["same_current_scorer_relative_gain"] for source, result in report["datasets"].items()}
    gate = {"same_current_scorer_relative_gains": gains, "absolute_threshold": .011,
            "exceeded_datasets": [source for source, gain in gains.items() if abs(gain) >= .011],
            "passed": all(abs(gain) < .011 for gain in gains.values()),
            "note_zh": "桥接不是训练收益；未通过时先汇报协调者，不能开训。"}
    (WORK / "bridge-gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2))
    publish(WORK / "bridge-gate.json")
    print(json.dumps(gate, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
