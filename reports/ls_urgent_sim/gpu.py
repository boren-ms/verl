"""专用pool上一次模型加载完成六组greedy解码，并保存预算与逐句产物。"""

import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import blobfile as bf
import ray
import yaml
from ray.job_submission import JobSubmissionClient

from recipe.phimm.agentic.scoring import score_response

ROOT = Path("/tmp/ls_urgent_sim/step1")
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"
IDENTIFIER = "ls-urgent-step1-seed-six-groups-20261216"
EXPERIMENT = "ls_urgent_sim_step1_seed_20261216"


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    bf.copy(PREFIX + "/decode_package.json", str(ROOT / "decode_package.json"), overwrite=True)
    receipt = json.loads((ROOT / "decode_package.json").read_text())
    archive = ROOT / "decode_audio.tar"
    if not archive.exists():
        bf.copy(PREFIX + "/decode_audio.tar", str(archive))
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("解码包SHA256不一致")
    with tarfile.open(archive) as stream:
        stream.extractall(ROOT, filter="data")
    counts = {}
    for name, manifest in receipt["manifests"].items():
        rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
        counts[name] = len(rows)
        for row in rows:
            if not Path(row["audio_path"].split("!")[0]).is_file():
                raise ValueError("缺少音频: " + row["audio_path"])
    if sum(counts.values()) != 16677:
        raise ValueError("六组覆盖错误: " + str(counts))
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OAIPKG_DISABLE_META_MISSING="1",
        DATA_PATH="az://orngwus2cresco/data",
        USER_HOME_PATH="az://orngwus2cresco/data/boren",
        USER_DATA_PATH="az://orngwus2cresco/data/boren/data",
        USER_OUTPUT_PATH="az://orngwus2cresco/data/boren/outputs",
    )
    command = [
        "python",
        "-m",
        "recipe.phimm.main_asr_eval",
        "--config-path",
        "config/v2611_dev/urgent",
        "--config-name",
        "eval_ls_urgent_seed",
        "trainer.experiment_name=" + EXPERIMENT,
    ]
    effective = subprocess.check_output(command + ["--cfg", "job", "--resolve"], text=True)
    config = yaml.safe_load(effective)
    # 在模型加载前实际调用六组scorer，防止新增data_source漏配造成整批丢失。
    for dataset in config["data"]["val_data"]:
        source = dataset["post_process"]["add_field"]["fields"]["data_source"]
        result = score_response(
            config,
            {"data_source": source, "reward_model": {"ground_truth": "THE QUICK BROWN FOX"}},
            "THE QUICK BROWN FOX",
        )
        if result["n_err"] != 0 or result["n_ref"] != 4:
            raise ValueError("scorer预检失败: " + source)
    (ROOT / "effective_eval.yaml").write_text(effective)
    bf.copy(str(ROOT / "effective_eval.yaml"), PREFIX + "/effective_eval.yaml", overwrite=True)
    ray.init(address="auto", log_to_driver=False)
    if ray.cluster_resources().get("GPU", 0) != 8:
        raise ValueError("Ray必须可见8 GPU")
    client = JobSubmissionClient("http://" + ray._private.worker.global_worker.node.address_info["webui_url"])
    ray.shutdown()
    existing = {job.submission_id: job for job in client.list_jobs()}
    active = [key for key, job in existing.items() if not job.status.is_terminal()]
    if active:
        raise RuntimeError("专用pool已有活动job: " + str(active))
    if IDENTIFIER in existing:
        raise RuntimeError("本轮ID已使用，禁止自动重跑")
    subprocess.run(
        [
            "python",
            "plugins/phimm/submit.py",
            "--submission-id",
            IDENTIFIER,
            "--evaluate",
            "--config-path",
            "config/v2611_dev/urgent",
            "--config-name",
            "eval_ls_urgent_seed",
            "trainer.experiment_name=" + EXPERIMENT,
        ],
        check=True,
    )
    (ROOT / "submission.json").write_text(json.dumps({"submission_id": IDENTIFIER, "counts": counts}))
    bf.copy(str(ROOT / "submission.json"), PREFIX + "/submission.json", overwrite=True)
    while True:
        info = client.get_job_info(IDENTIFIER)
        (ROOT / "ray.log").write_text(client.get_job_logs(IDENTIFIER))
        if info.status.is_terminal():
            break
        print(
            json.dumps({"status": str(info.status), "elapsed_s": (time.time() * 1000 - info.start_time) / 1000}),
            flush=True,
        )
        time.sleep(20)
    bf.copy(str(ROOT / "ray.log"), PREFIX + "/ray.log", overwrite=True)
    timing = {
        "submission_id": IDENTIFIER,
        "status": str(info.status),
        "counts": counts,
        "start_ms": info.start_time,
        "end_ms": info.end_time,
        "ray_gpu_hours": 8 * (info.end_time - info.start_time) / 3600000,
    }
    (ROOT / "timing.json").write_text(json.dumps(timing, indent=2))
    bf.copy(str(ROOT / "timing.json"), PREFIX + "/timing.json", overwrite=True)
    if str(info.status) != "SUCCEEDED":
        raise RuntimeError("Ray作业失败，见ray.log")
    source = Path("/root/checkpoints/v2611_eval") / EXPERIMENT / "val_data_gen/0.jsonl"
    if len(source.read_text().splitlines()) != 16677:
        raise ValueError("逐句结果不完整")
    bf.copy(str(source), PREFIX + "/results.jsonl", overwrite=True)
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
