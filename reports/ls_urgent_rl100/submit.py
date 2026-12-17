"""研究线：显式授权、代码和数据双重钉住后才允许向已分配pool提交。"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from reports.ls_urgent_rl100.prepare import (
    CONFIG_NAME,
    EXPECTED_MANIFEST,
    ROOT,
    TRAIN_PREFIX,
    configuration,
    digest,
    now,
    verify_configuration,
)

WANDB = {"WANDB_BASE_URL": "https://msaip.wandb.io", "WANDB_ENTITY": "genai", "WANDB_PROJECT": "v2611"}
TN_PATH = "plugins/phimm/src/recipe/phimm/utils/tn.py"
RUN = "remax_2611s3a_lsurgent_rl100_20261217"
TRAIN_MANIFEST_SHA256 = "031ac6a7b8e16a59010ae74106a24c30087b856726b9e4660b14245bad797092"


def check_manifest(manifest, config):
    if config.asr.training_manifest_sha256 != TRAIN_MANIFEST_SHA256 or EXPECTED_MANIFEST != TRAIN_MANIFEST_SHA256:
        raise ValueError("配置、CPU核验与提交脚本的manifest SHA256必须一致")
    if hashlib.sha256(manifest).hexdigest() != TRAIN_MANIFEST_SHA256 or len(manifest.splitlines()) != 12800:
        raise ValueError("开训前manifest SHA256或条数不符")


def check_pin(pin):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    if head != pin["commit"]:
        raise ValueError("HEAD与训练钉住commit不符")
    if pin["tn_path"] != TN_PATH or digest(ROOT / TN_PATH) != pin["tn_sha256"]:
        raise ValueError("实际TN路径或SHA256不符")
    if pin.get("manifest_sha256") != TRAIN_MANIFEST_SHA256 or pin.get("manifest_uri") != TRAIN_PREFIX + "/data.jsonl":
        raise ValueError("训练钉住回执的manifest路径或SHA256不符")
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "plugins", "verl", "reports/ls_urgent_rl100"], cwd=ROOT, check=True
    )
    return head


def check_approval(approval):
    if approval.get("experiment_checks_approved") is not True:
        raise ValueError("缺少实验五项检查批准")
    if approval.get("canonical_tn_path_approved") is not True:
        raise ValueError("任务所写verl/utils/tn.py不存在，须先批准实际TN路径")
    if not approval.get("pool") or not approval.get("pool_assignment_reference"):
        raise ValueError("缺少明确的pool分配通知")
    if approval.get("budget_gpu_hours") != 60:
        raise ValueError("预算必须为60 GPU h")
    if not 0 < approval.get("seed_alignment_relative_tolerance", 0) <= 0.005:
        raise ValueError("seed对齐容差必须不超过0.5%")
    if approval.get("minimum_trend_relative_gain", 0) <= approval["seed_alignment_relative_tolerance"]:
        raise ValueError("预注册最小效应必须超过seed链路差异")


def execute(pin_path, approval_path, execute_job):
    pin = json.loads(pin_path.read_text())
    approval = json.loads(approval_path.read_text())
    config = configuration()
    verify_configuration(config)
    check_approval(approval)
    head = check_pin(pin)
    command = [
        sys.executable,
        "plugins/phimm/submit.py",
        "--submission-id",
        RUN,
        "--config-path",
        "config/v2611_dev/earnings/prompt_ctx",
        "--config-name",
        CONFIG_NAME.rsplit("/", 1)[-1],
    ]
    if not execute_job:
        print(
            json.dumps(
                {"line": "研究线", "observed_pst": now(), "commit": head, "command": command, "submitted": False},
                ensure_ascii=False,
            )
        )
        return
    if ROOT != Path("/root/code/verl"):
        raise ValueError("只允许在已分配节点的/root/code/verl执行")
    if os.environ.get("BRIX_POOL_GROUP") != approval["pool"]:
        raise ValueError("当前pool与分配通知不同")
    for key, expected in WANDB.items():
        if os.environ.get(key) != expected:
            raise ValueError("W&B非秘密配置与原run不一致：" + key)
    if not os.environ.get("WANDB_API_KEY"):
        raise ValueError("W&B凭据未注入；不得打印凭据")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--system",
            "--no-deps",
            "-e",
            ".",
            "-e",
            "plugins/phimm",
            "-e",
            "plugins/qwen35_audio",
        ],
        check=True,
        cwd=ROOT,
    )
    for module in ("verl", "recipe.phimm", "hf_qwen35_audio"):
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None or not Path(spec.origin).is_relative_to(ROOT):
            raise ValueError("editable import不在/root/code/verl：" + module)
    import blobfile as bf
    import ray
    from ray.job_submission import JobSubmissionClient

    with bf.BlobFile(TRAIN_PREFIX + "/data.jsonl", "rb") as stream:
        check_manifest(stream.read(), config)
    ray.init(address="auto", log_to_driver=False)
    try:
        nodes = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU", 0) > 0]
        if len(nodes) != 1 or nodes[0]["Resources"]["GPU"] != 8:
            raise ValueError("必须是单节点8 GPU")
        dashboard = ray._private.worker.global_worker.node.address_info["webui_url"]
        client = JobSubmissionClient("http://" + dashboard)
        active = [job for job in client.list_jobs() if str(job.status).lower().split(".")[-1] in ("running", "pending")]
        if active:
            raise ValueError("Ray尚有活跃作业，禁止提交")
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if apps.strip():
            raise ValueError("GPU尚有进程，禁止提交")
    finally:
        ray.shutdown()
    check_pin(pin)
    os.environ["LSURGENT_APPROVAL_FILE"] = str(approval_path.resolve())
    command.append("+ray_kwargs.ray_init.runtime_env.env_vars.LSURGENT_APPROVAL_FILE=" + str(approval_path.resolve()))
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    arguments = parser.parse_args()
    execute(arguments.pin, arguments.approval, arguments.execute)
