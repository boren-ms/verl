"""Local scoring for base-model-compare (CPU).

usage: python score.py SYSTEM RAW_RUN_DIR DATASET[,DATASET...] [--speaker-map-dir DIR --threshold T]

SYSTEM is a label such as m0, m1, m2-thr0.4. RAW_RUN_DIR is the local mirror of
az://.../base-model-compare/results/<run>/. Converted details and scores go to
$BMC/scores/<SYSTEM>/<dataset>/ . Public sets use meeting_eval exactly as the
VibeVoice reproduction (score_one.sh: --lenient-parse, Qwen normalizer, cn_tn);
mean8 sets use the base set's references. DavidAI uses davidai_score.py.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

BMC = Path(os.environ.get("BMC", "/home/boren/data/bmc"))
VV = Path("/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro")
REPO = Path(__file__).resolve().parents[4]
PY = str(VV / "scoring/.venv/bin/python")
ENV = {**os.environ, "PYTHONPATH": f"{REPO}/plugins/vibevoice_asr/src:{REPO}/plugins/phimm/src:{REPO}"}
LANG = {"ami-ihm": "en", "ami-sdm": "en", "aishell4-test": "zh", "alimeeting-test": "zh", "ami-dev": "en"}
# P3v3: AMI dev (protocol checkpoint-selection set) uses the B0 error-analysis references.
REF = {"ami-dev": Path(os.environ.get("AMI_DEV_REF", "/home/boren/data/diar-grpo-e0/b0root/prepared/ami-dev"))}

p = argparse.ArgumentParser()
p.add_argument("system")
p.add_argument("raw_run_dir", type=Path)
p.add_argument("datasets")
p.add_argument("--speaker-map-dir", type=Path)
a = p.parse_args()
for ds in a.datasets.split(","):
    out = BMC / "scores" / a.system / ds
    out.mkdir(parents=True, exist_ok=True)
    details = out / "details.jsonl"
    cmd = [PY, "-m", "vibevoice_asr.moss.convert", str(a.raw_run_dir / ds / "w*" / "details.raw.jsonl"), str(details)]
    if a.speaker_map_dir:
        cmd += ["--speaker-map", str(a.speaker_map_dir / ds / f"speaker_map.thr{a.system.split('thr')[1]}.json")]
    subprocess.run(cmd, check=True, env=ENV)
    if ds == "davidai-test":
        subprocess.run([PY, str(Path(__file__).with_name("davidai_score.py")), str(out / "davidai"), f"{a.system}=details:{details}"],
                       check=True, env=ENV, stdout=open(out / "davidai.log", "w"), stderr=subprocess.STDOUT)
        continue
    base = ds.removesuffix("-mean8")
    ref = REF.get(base, VV / "prepared" / base)
    eval_dir = out / "eval"
    if eval_dir.exists():
        subprocess.run(["rm", "-rf", str(eval_dir)], check=True)
    subprocess.run([PY, "-m", "vibevoice_asr.meeting_eval", "--details", str(details),
                    "--reference-seglst", str(ref / "reference.seglst.json"), "--reference-rttm", str(ref / "reference.rttm"),
                    "--uem", str(ref / "reference.uem"), "--language", LANG[base], "--qwen-eval-dir", str(VV / "qwen2_audio_eval"),
                    "--output-dir", str(eval_dir), "--lenient-parse", "--no-speaker-limit"], check=True, env=ENV,
                   stdout=open(out / "eval.log", "w"), stderr=subprocess.STDOUT)
    print(a.system, ds, (eval_dir / "summary.json").read_text().replace("\n", " "), flush=True)
