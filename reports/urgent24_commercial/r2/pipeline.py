import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path("/tmp/urgent24_commercial/r2")
SOURCE = Path(__file__).resolve().parent
PREFIX = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/r2"
CPU = "remax-b2-2nd33-lf-n1-critical"
GPU = "seed-s3v2-enus-n1-critical"
BRIX = ["picker", "brix"]
CLOCK = None
ENVIRONMENT = (
    "cd /tmp/urgent24_commercial/checkout && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
    "MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "
    "PYTHONPATH=/tmp/urgent24_commercial/checkout/plugins/phimm/src:/tmp/urgent24_commercial/checkout; "
)
PYTHON = "nice -n 19 ionice -c 3 /tmp/urgent24_commercial/.venv/bin/python -u "


def now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()


def execute(arguments, **kwargs):
    print(now(), shlex.join(arguments), flush=True)
    return subprocess.run(arguments, check=True, **kwargs)


def remote(pool, command, **kwargs):
    return execute(
        BRIX + ["ssh", "-c", "prod-westus2-cw-6", "-n", "boren", pool, "--", "bash -l -c " + shlex.quote(command)],
        **kwargs,
    )


def copy(source, destination):
    execute(["bbb", "cp", "-f", "--concurrency", "2", str(source), str(destination)])


def status(subject, text):
    execute(
        [
            "orca",
            "orchestration",
            "task-update",
            "--from",
            "orca_session_id:0df9bf0b-0322-42f3-b8e8-3faaf8419a9f",
            "--note",
            subject + "：" + text,
        ]
    )
    execute(
        [
            "orca",
            "orchestration",
            "send",
            "--from",
            "orca_session_id:0df9bf0b-0322-42f3-b8e8-3faaf8419a9f",
            "--type",
            "status",
            "--subject",
            subject,
            "--body",
            now() + " PST：" + text,
            "--task-id",
            "task_78f937abd2ea",
            "--dispatch-id",
            "ctx_7795df660271",
        ]
    )


def cpu_render(name, offset=0, seed=0, late=1.0, frozen=False):
    command = (
        PYTHON
        + "/tmp/urgent24_commercial/r2/run.py render --name "
        + name
        + " --seed "
        + str(seed)
        + (" --freeze" if frozen else " --offset " + str(offset) + " --late-gain " + str(late))
        + " > /tmp/urgent24_commercial/r2/"
        + name
        + ".render.log 2>&1"
    )
    if not frozen:
        return "test -f /tmp/urgent24_commercial/r2/" + name + ".package.json || { " + command + "; }"
    return command


def pair(first, second):
    remote(
        CPU,
        ENVIRONMENT
        + "{ "
        + first
        + " & first=$!; "
        + second
        + " & second=$!; wait $first; first_status=$?; wait $second; second_status=$?; "
        "test $first_status -eq 0 -a $second_status -eq 0; }",
    )


def gpu_used():
    return 8 * (CLOCK.get("end_unix", time.time()) - CLOCK["start_unix"]) / 3600 if CLOCK else 0


def watchdog():
    clock = json.loads((ROOT / "gpu_clock.json").read_text())
    remaining = max(0, 7.7 * 3600 / 8 - (time.time() - clock["start_unix"]))
    time.sleep(remaining)
    if not (ROOT / "pool_final_paused.json").exists():
        execute(BRIX + ["pause", "-c", "prod-westus2-cw-6", "-n", "boren", GPU])
        (ROOT / "watchdog_triggered.txt").write_text(now() + " 达到7.7 GPU h，执行强制预算停机。\n")


def pause():
    execute(BRIX + ["pause", "-c", "prod-westus2-cw-6", "-n", "boren", GPU])
    for attempt in range(24):
        result = execute(
            BRIX + ["pools", "-a", "-c", "prod-westus2-cw-6", "-n", "boren", GPU, "-o", "json"],
            capture_output=True,
            text=True,
        )
        records = json.loads(result.stdout)
        if records[0]["spec"]["pause"] is True and records[0]["status"]["existing_pods"] == 0:
            path = ROOT / "pool_final_paused.json"
            path.write_text(result.stdout)
            CLOCK["end_unix"] = time.time()
            CLOCK["end_pst"] = now()
            (ROOT / "gpu_clock.json").write_text(json.dumps(CLOCK, indent=2))
            accounting = {
                "time_pst": now(),
                "gpu_budget_hours": 8,
                "gpu_count": 8,
                "gpu_hours_upper_bound": 8 * (CLOCK["end_unix"] - CLOCK["start_unix"]) / 3600,
                "gpu_clock": CLOCK,
                "pool_spec_pause": True,
                "pool_existing_pods": 0,
                "cpu_nice": 19,
                "cpu_threads": 1,
                "cpu_workers_max": 2,
                "scheme_b": "未启动：A的8次解码及启动/渲染空档后不足以完整执行B同流程并保留停机余量",
            }
            timings = []
            for name in [
                "grid_m3",
                "grid_m15",
                "grid_zero",
                "grid_p15",
                "late07",
                "final_seed0",
                "final_seed1",
                "final_seed2",
            ]:
                try:
                    copy(PREFIX + "/logs/" + name + ".timing.json", ROOT / (name + ".timing.json"))
                    timings.append(json.loads((ROOT / (name + ".timing.json")).read_text()))
                except subprocess.CalledProcessError:
                    pass
            accounting["ray_jobs"] = timings
            accounting["ray_gpu_hours"] = sum(record["ray_gpu_hours"] for record in timings)
            (ROOT / "resource_accounting.json").write_text(json.dumps(accounting, ensure_ascii=False, indent=2))
            for filename in ["pool_final_paused.json", "gpu_clock.json", "resource_accounting.json"]:
                copy(ROOT / filename, PREFIX + "/" + filename)
            return
        time.sleep(5)
    raise RuntimeError("未能核验Paused且0pods，必须立即上报")


def main():
    global CLOCK
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "gpu_clock.json").exists():
        raise RuntimeError("本轮GPU账本已存在，禁止重置预算或重跑；先核对既有状态，新实验使用新目录与ID。")
    for filename in ["run.py", "analyze.py", "test_calibration.py", "preregister.json"]:
        copy(SOURCE / filename, PREFIX + ("/scripts/" if filename.endswith(".py") else "/") + filename)
    remote(
        CPU,
        ENVIRONMENT
        + PYTHON
        + "-c "
        + shlex.quote(
            "import blobfile as bf; "
            + "; ".join(
                "bf.copy("
                + repr(PREFIX + "/scripts/" + filename)
                + ", "
                + repr(str(ROOT / filename))
                + ", overwrite=True)"
                for filename in ["run.py", "analyze.py", "test_calibration.py"]
            )
        ),
    )
    remote(
        CPU,
        "while ! test -f /tmp/urgent24_commercial/r2/grid_m3.package.json || "
        "! test -f /tmp/urgent24_commercial/r2/grid_m15.package.json; do sleep 15; done",
        timeout=2400,
    )
    pair(cpu_render("grid_zero"), cpu_render("grid_p15", 1.5))
    pair(
        cpu_render("late07", -1.5, late=0.7),
        PYTHON + "-m pytest -q /tmp/urgent24_commercial/r2/test_calibration.py "
        "> /tmp/urgent24_commercial/r2/tests.log 2>&1",
    )
    status(
        "第二轮阶段1完成：五版CPU素材已备齐",
        "四SNR网格、late0.7单切片及3折已固定，CPU测试完成；即将启动专用pool，预算8 GPU h。"
        "按上一轮每次约270秒和5次网格解码，网格阶段ETA为当前时间后约27分钟；正式三版另约20分钟。",
    )
    CLOCK = {
        "start_unix": time.time(),
        "start_pst": now(),
        "gpu_count": 8,
        "budget_gpu_hours": 8,
        "pool": GPU,
        "base_commit": "b7d756af79980fb8d7969a1ac0ba2324005e6fe3",
    }
    (ROOT / "gpu_clock.json").write_text(json.dumps(CLOCK, indent=2))
    copy(ROOT / "gpu_clock.json", PREFIX + "/gpu_clock.json")
    guard = subprocess.Popen(
        [sys.executable, str(SOURCE / "pipeline.py"), "--watchdog"],
        stdout=(ROOT / "watchdog.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        execute(BRIX + ["resume", "-c", "prod-westus2-cw-6", "-n", "boren", GPU])
        ready = False
        for attempt in range(40):
            result = execute(
                BRIX + ["pools", "-a", "-c", "prod-westus2-cw-6", "-n", "boren", GPU, "-o", "json"],
                capture_output=True,
                text=True,
            )
            (ROOT / "pool_after_resume.json").write_text(result.stdout)
            if json.loads(result.stdout)[0]["status"].get("scheduled_pods", 0) == 1:
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise RuntimeError("pool启动超时")
        execute(["bpush", GPU], env={**os.environ, "BRIX_AVAILABLE_CLUSTERS": "prod-westus2-cw-6"})
        for attempt in range(18):
            try:
                remote(GPU, "cd /root/code/verl && ray status", timeout=25)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 17:
                    raise
                time.sleep(10)
        remote(
            GPU,
            "cd /root/code/verl && ray status && ray job list && "
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader && "
            "mkdir -p /tmp/urgent24_commercial/r2 && python -c "
            + shlex.quote(
                "import blobfile as bf; "
                + "; ".join(
                    "bf.copy(" + repr(PREFIX + "/" + source) + ", " + repr(str(ROOT / target)) + ", overwrite=True)"
                    for source, target in [("scripts/run.py", "run.py"), ("gpu_clock.json", "gpu_clock.json")]
                )
            ),
        )
        for name in ["grid_m3", "grid_m15", "grid_zero", "grid_p15", "late07"]:
            remote(
                GPU,
                "cd /root/code/verl && python -u /tmp/urgent24_commercial/r2/run.py decode --name " + name,
                timeout=max(30, (7.4 - gpu_used()) * 3600 / 8),
            )
        remote(
            CPU,
            ENVIRONMENT + PYTHON + "/tmp/urgent24_commercial/r2/analyze.py calibrate "
            "> /tmp/urgent24_commercial/r2/calibrate.log 2>&1",
        )
        copy(PREFIX + "/freeze.json", ROOT / "freeze.json")
        copy(PREFIX + "/calibration.json", ROOT / "calibration.json")
        status(
            "第二轮阶段2完成：网格与OOF拟合已冻结",
            "当前累计" + f"{gpu_used():.3f}" + " GPU h/8，freeze已上传，开始正式三seed真实解码；"
            "不再按正式结果改参。预计当前时间后20分钟完成解码并暂停，依据3次约270秒加CPU双worker备料。",
        )
        pair(cpu_render("final_seed0", seed=0, frozen=True), cpu_render("final_seed1", seed=1, frozen=True))
        remote(CPU, ENVIRONMENT + cpu_render("final_seed2", seed=2, frozen=True))
        for name in ["final_seed0", "final_seed1", "final_seed2"]:
            remote(
                GPU,
                "cd /root/code/verl && python -u /tmp/urgent24_commercial/r2/run.py decode --name " + name,
                timeout=max(30, (7.4 - gpu_used()) * 3600 / 8),
            )
    finally:
        pause()
        guard.terminate()
    remote(
        CPU,
        ENVIRONMENT + PYTHON + "/tmp/urgent24_commercial/r2/analyze.py report "
        "> /tmp/urgent24_commercial/r2/report.log 2>&1",
    )
    for filename in ["report.md", "acceptance.json", "grid_curves.png", "folds.json", "official_meta.tsv"]:
        copy(PREFIX + "/" + filename, ROOT / filename)
    copy(ROOT / "report.md", "/tmp/urgent24_commercial_r2.md")
    status(
        "第二轮阶段3完成：正式三版与停机完成",
        "三版真实解码完成，专用pool已核验Paused且0pods；GPU上界"
        + f"{gpu_used():.3f}"
        + "/8 GPU h，正在最终验收表、代码提交推送与Azure逐字节回读；ETA当前时间后10分钟。",
    )


if __name__ == "__main__":
    watchdog() if "--watchdog" in sys.argv else main()
