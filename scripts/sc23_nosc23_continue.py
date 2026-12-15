"""研究线：本组1367步成功后连续导出和终评，CPU离线打分另行执行。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request

import blobfile as bf


CONFIG = "remax_2611s3a_org_only_v2d_eurs_domain_segalign"
TRAIN = CONFIG + "_20261214"
EVALUATION = "sc23-nosc23-s1367-e7-20261214"
ROOT = Path("/root/sc23-ablation-nosc23")
PREFIX = "az://orngwus2cresco/data/boren/outputs/v2611/"


def get(suffix):
    with urllib.request.urlopen("http://127.0.0.1:8265/api/jobs" + suffix, timeout=60) as stream:
        return json.load(stream)


def save(phase, **details):
    state = {"研究线": "sc23-ablation", "phase": phase,
             "observed_utc": datetime.now(timezone.utc).isoformat(), **details}
    (ROOT / "continuation-state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(state, ensure_ascii=False), flush=True)


def wait(job):
    while True:
        status = str(get("/" + job)["status"]).lower()
        if status == "succeeded":
            return
        if status in ("failed", "stopped"):
            raise RuntimeError(f"{job}异常结束：{status}，不自动重试或修改参数")
        time.sleep(30)


def idle():
    for attempt in range(30):
        jobs = [job for job in get("/") if str(job["status"]).lower() in ("running", "pending")]
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                        "--format=csv,noheader"], text=True).strip()
        if not jobs and not apps:
            return
        time.sleep(10)
    raise RuntimeError("仍存在活动作业或GPU进程，不抢占")


def run_logged(command, name):
    with (ROOT / name).open("w") as stream:
        subprocess.run(command, cwd="/root/code/verl", check=True, stdout=stream, stderr=subprocess.STDOUT)


def main():
    ROOT.mkdir(exist_ok=True)
    assert "--config-name " + CONFIG in get("/" + TRAIN)["entrypoint"]
    save("等待训练成功", training_job=TRAIN)
    wait(TRAIN)
    logs = get("/" + TRAIN + "/logs")["logs"]
    assert re.search(r"step:1367\s+-", logs), "训练未提供1367步完成日志，不导出其他终点"
    (ROOT / "train-final.log").write_text(logs)
    idle()
    save("导出1367步")
    run_logged(["nice", "-n", "19", "env", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
                "OPENBLAS_NUM_THREADS=2", "python", "scripts/sc23_ablation_export.py"], "export-1367.log")
    model = PREFIX + TRAIN + "/global_step_1367/hf_export_e7"
    assert bf.exists(model + "/export_verified.json")
    idle()
    assert not any(job.get("submission_id") == EVALUATION for job in get("/"))
    save("提交终点评测", evaluation_job=EVALUATION, model=model)
    run_logged(["python", "plugins/phimm/submit.py", "--submission-id", EVALUATION, "--evaluate",
                "--config-path", "config/v2611_dev/earnings/prompt_ctx", "--config-name", CONFIG,
                "trainer.experiment_name=" + EVALUATION, "trainer.val_only=true",
                "trainer.resume_mode=disable", "actor_rollout_ref.model.lora_rank=0",
                "actor_rollout_ref.model.path=" + model], "eval-submission.log")
    wait(EVALUATION)
    (ROOT / "eval-final.log").write_text(get("/" + EVALUATION + "/logs")["logs"])
    idle()
    outputs = {}
    for source in ("earnings21", "earnings22", "coraal", "es_mls", "urgent2024", "zh_aishell1"):
        uri = PREFIX + EVALUATION + "/val_data_gen/" + source + "/0.jsonl"
        size = bf.stat(uri).size
        assert size > 0
        outputs[source] = {"uri": uri, "bytes": size}
    save("B终点GPU评测完成，待CPU双口径离线打分", training_job=TRAIN,
         evaluation_job=EVALUATION, outputs=outputs)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("异常，等待决策", error=repr(error))
        raise
