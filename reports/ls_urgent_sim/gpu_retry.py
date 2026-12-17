"""沿用012002a7c入口、模型和greedy，仅增加同模型预检与整组持久化。"""

import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import blobfile as bf
import yaml
from ray.job_submission import JobSubmissionClient

from recipe.phimm.agentic.scoring import score_response
from reports.ls_urgent_sim.phases import EXPERIMENT, IDENTIFIER, PREFIX, ROOT, SOURCES

AUDIO_ROOT = Path("/tmp/ls_urgent_sim/step1")
AUDIO_PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    bf.copy(AUDIO_PREFIX + "/decode_package.json", str(ROOT / "decode_package.json"), overwrite=True)
    receipt = json.loads((ROOT / "decode_package.json").read_text())
    archive = AUDIO_ROOT / "decode_audio.tar"
    if not archive.exists():
        bf.copy(AUDIO_PREFIX + "/decode_audio.tar", str(archive))
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("模拟音频包SHA256变化，禁止执行")
    with tarfile.open(archive) as stream:
        stream.extractall(AUDIO_ROOT, filter="data")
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
    overrides = [
        "--config-path",
        "config/v2611_dev/urgent",
        "--config-name",
        "eval_ls_urgent_seed",
        "trainer.experiment_name=" + EXPERIMENT,
        "trainer.v1.trainer_class=reports.ls_urgent_sim.phase_trainer.LSPhasedEvalTrainer",
    ]
    effective = subprocess.check_output(
        ["python", "-m", "recipe.phimm.main_asr_eval", *overrides, "--cfg", "job", "--resolve"], text=True
    )
    config = yaml.safe_load(effective)
    model, sampling = config["actor_rollout_ref"]["model"], config["actor_rollout_ref"]["rollout"]["val_kwargs"]
    if model["lora_rank"] != 0 or "fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf" not in model["path"]:
        raise ValueError("seed模型发生变化")
    if sampling["do_sample"] or sampling["temperature"] != 0 or sampling["n"] != 1:
        raise ValueError("不是要求的greedy")
    for entry in config["data"]["val_data"]:
        source = entry["post_process"]["add_field"]["fields"]["data_source"]
        rows = [json.loads(line) for line in Path(entry["jsonl_paths"]).read_text().splitlines()]
        if len(rows) != SOURCES[source] or any(not Path(row["audio_path"].split("!")[0]).is_file() for row in rows):
            raise ValueError("输入覆盖或音频变化: " + source)
        scored = score_response(
            config,
            {"data_source": source, "reward_model": {"ground_truth": "THE QUICK BROWN FOX"}},
            "THE QUICK BROWN FOX",
        )
        if (scored["n_err"], scored["n_ref"]) != (0, 4):
            raise ValueError("scorer调用失败")
    (ROOT / "effective_eval.yaml").write_text(effective)
    bf.copy(str(ROOT / "effective_eval.yaml"), PREFIX + "/effective_eval.yaml", overwrite=True)
    client = JobSubmissionClient("http://127.0.0.1:9209")
    jobs = client.list_jobs()
    if any(not job.status.is_terminal() for job in jobs) or any(job.submission_id == IDENTIFIER for job in jobs):
        raise ValueError("pool已有活动job或本轮ID已经使用，禁止覆盖")
    subprocess.run(
        ["python", "plugins/phimm/submit.py", "--submission-id", IDENTIFIER, "--evaluate", *overrides], check=True
    )
    published = set()
    last_upload = 0
    while True:
        info = client.get_job_info(IDENTIFIER)
        logs = client.get_job_logs(IDENTIFIER)
        (ROOT / "ray.log").write_text(logs)
        for line in logs.splitlines():
            if ("LS_PHASE_BEGIN=" in line or "LS_PHASE_COMPLETE=" in line) and line not in published:
                print(line, flush=True)
                published.add(line)
        if time.time() - last_upload > 60 or info.status.is_terminal():
            bf.copy(str(ROOT / "ray.log"), PREFIX + "/ray.log", overwrite=True)
            last_upload = time.time()
        print(
            json.dumps({"status": str(info.status), "elapsed_s": (time.time() * 1000 - info.start_time) / 1000}),
            flush=True,
        )
        if info.status.is_terminal():
            break
        time.sleep(10)
    timing = {
        "status": str(info.status),
        "start_ms": info.start_time,
        "end_ms": info.end_time,
        "submission_id": IDENTIFIER,
    }
    (ROOT / "timing.json").write_text(json.dumps(timing, indent=2))
    bf.copy(str(ROOT / "timing.json"), PREFIX + "/timing.json", overwrite=True)
    if str(info.status) != "SUCCEEDED":
        raise RuntimeError("本轮Ray未成功，已完成整组结果保留在groups/")
    combined = []
    for source in SOURCES:
        directory = ROOT / "groups" / source
        if not (directory / "complete.json").exists():
            raise ValueError("缺少完整组提交标记")
        combined.extend((directory / "0.jsonl").read_text().splitlines())
    if len(combined) != 16677:
        raise ValueError("完整结果覆盖变化")
    (ROOT / "results.jsonl").write_text("\n".join(combined) + "\n")
    bf.copy(str(ROOT / "results.jsonl"), PREFIX + "/results.jsonl", overwrite=True)
    bf.copy(str(ROOT / "results.jsonl"), AUDIO_PREFIX + "/results.jsonl", overwrite=True)


if __name__ == "__main__":
    main()
