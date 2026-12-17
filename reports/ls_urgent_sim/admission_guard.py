"""到约定截止时仅暂停仍未获得GPU的本轮专用pool，并唤醒原线程交付。"""

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def decision(timestamp, config, clock, pool):
    deadline = datetime.fromisoformat(config["deadline_pst"])
    if datetime.fromtimestamp(timestamp, deadline.tzinfo).date() > deadline.date():
        return "expired_date"
    for key in ("name", "namespace", "cluster", "created_at", "workload"):
        if pool.get(key) != config["pool_identity"].get(key):
            raise ValueError(f"pool身份变化，禁止操作: {key}")
    if timestamp < deadline.timestamp():
        return "before_deadline"
    if clock.get("allocation_start_unix") is not None:
        return "allocated"
    if pool["status"]["existing_pods"] or pool["status"]["scheduled_pods"]:
        return "allocated"
    return "already_paused" if pool["spec"]["pause"] else "stop_unallocated"


def process_matches(config):
    try:
        status = Path(f"/proc/{config['launcher_pid']}/stat").read_text().split()
        command = Path(f"/proc/{config['launcher_pid']}/cmdline").read_bytes().decode().replace("\0", " ")
    except FileNotFoundError:
        return False
    return (
        status[21] == config["launcher_start_ticks"]
        and config.get("launcher_match", "reports/ls_urgent_sim/launch_gpu.py") in command
    )


def main(path, check_only=False):
    config = json.loads(path.read_text())
    root = Path(config["root"])
    scope = ["-c", "prod-westus2-cw-6", "-n", "boren", "seed-s3v2-enus-n1-critical"]

    def observe():
        result = subprocess.run(
            [config["picker"], "brix", "pools", "-a"] + scope + ["-o", "json"],
            check=True,
            text=True,
            capture_output=True,
            timeout=30,
        )
        return result.stdout, json.loads(result.stdout)[0]

    deadline = datetime.fromisoformat(config["deadline_pst"])
    current = datetime.now(deadline.tzinfo)
    if not check_only and current.date() > deadline.date():
        print(current.isoformat(), "expired_date", flush=True)
        return
    if not check_only and current < deadline:
        raise RuntimeError("截止时间未到，不执行或投递")
    try:
        raw, pool = observe()
        clock = json.loads((root / "gpu_clock.json").read_text())
        state = decision(time.time(), config, clock, pool)
        print(datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(), state, flush=True)
        if check_only:
            return
        if state in ("stop_unallocated", "already_paused"):
            (root / "admission_deadline_reached.json").write_text(
                json.dumps(
                    {
                        "deadline_pst": config["deadline_pst"],
                        "observed_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
                        "status": "截止时仍无GPU；只交付阶段报告，未做LS解码",
                        "decision": state,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            # 只中断本轮已登记的launcher，令其finally暂停并保存账本。
            if process_matches(config):
                os.kill(config["launcher_pid"], signal.SIGINT)
                for attempt in range(60):
                    time.sleep(3)
                    if not process_matches(config):
                        break
            if process_matches(config):
                raise RuntimeError("本轮launcher未退出，需原线程检查，禁止盲目操作")
            # launcher提前退出时，也补做本轮明确授权的暂停和核验。
            subprocess.run([config["picker"], "brix", "pause"] + scope, check=True, timeout=60)
            for attempt in range(12):
                raw, pool = observe()
                if pool["spec"]["pause"] and pool["status"]["existing_pods"] == 0:
                    (root / "pool_deadline_paused.json").write_text(raw)
                    break
                time.sleep(3)
            else:
                raise RuntimeError("截止暂停未核验为Paused且0pods")
    finally:
        # 资源保护独立于AI排队；完成后再向固定原线程投递交付指令。
        prompt = (
            "继续LS URGENT step1原任务，先检查/tmp/ls_urgent_sim/step1/admission_deadline_reached.json、"
            "pool_deadline_paused.json及gpu_clock.json。协调者要求2026-12-16 23:00 PST仍未拿到GPU则"
            "暂停专用pool并交回阶段报告；若已拿到GPU则继续已授权解码和4 GPU h预算。"
            "如果截止未分配且已核验Paused/0pods，更新中文报告明确LS解码未做，完成归档、停用本线程"
            "定时器及本次截止cron，并按原dispatch发送一次worker_done，说明后续由协调者安排。"
            "若保护脚本失败，先按日志修复并核验只暂停本任务pool；禁止修改其他pool或停止其他人的任务。"
        )
        prompt = config.get("resume_prompt", prompt)
        if not check_only:
            subprocess.run(
                [config["codex"], "queue", "--thread", config["thread"], "--message", prompt, "--resume"],
                check=True,
                timeout=45,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    main(arguments.config, arguments.check_only)
