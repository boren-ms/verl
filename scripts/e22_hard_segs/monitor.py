import argparse
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

from ray.job_submission import JobSubmissionClient


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aq-job", required=True)
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    deadline = datetime.datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
    client = JobSubmissionClient("http://localhost:8265")
    work = Path("/root/e22-hard-segs")
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    jobs = [args.aq_job]
    vox_submitted = False
    while True:
        status = {}
        for job in jobs:
            state = str(client.get_job_status(job)).lower().rsplit(".", 1)[-1]
            status[job] = state
            text = client.get_job_logs(job)
            (logs / (job + ".log")).write_text(text)
            print(now().isoformat(), job, state, "日志字节", len(text.encode()), flush=True)
            print("\n".join(text.splitlines()[-4:]), flush=True)
        (work / "monitor-status.json").write_text(json.dumps({
            "time": now().isoformat(), "deadline": deadline.isoformat(), "jobs": status,
        }, ensure_ascii=False, indent=2))
        if now() >= deadline:
            for job, state in status.items():
                if state in ("pending", "running"):
                    client.stop_job(job)
            raise SystemExit("累计分配预算保护：已停止本任务推理，请立即核验并暂停自建pool。")
        if any(state in ("failed", "stopped") for state in status.values()):
            raise SystemExit("本任务作业异常结束，停止后续自动提交。")
        if status[args.aq_job] == "succeeded" and not vox_submitted:
            if not (work / "voxpopuli.jsonl").exists():
                print("等待远程VoxPopuli固定清单", flush=True)
            else:
                job = "e22-hard-vox-20261215"
                env = {**os.environ, "DATA_PATH": "az://orngwus2cresco/data",
                       "USER_HOME_PATH": "az://orngwus2cresco/data/boren",
                       "USER_DATA_PATH": "az://orngwus2cresco/data/boren/data",
                       "USER_OUTPUT_PATH": "az://orngwus2cresco/data/boren/outputs"}
                subprocess.run([
                    "python", "plugins/phimm/submit.py", "--submission-id", job, "--evaluate",
                    "--config-path", "/root/code/verl/scripts/e22_hard_segs", "--config-name", "eval",
                    "data.val_data.0.jsonl_paths=/root/e22-hard-segs/voxpopuli.jsonl",
                    "trainer.experiment_name=e22_hard_segs_20261215_vox",
                ], env=env, check=True)
                jobs.append(job)
                vox_submitted = True
        if vox_submitted and all(state == "succeeded" for state in status.values()) and len(status) == 2:
            print("三类来源推理均已完成", now().isoformat(), flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
