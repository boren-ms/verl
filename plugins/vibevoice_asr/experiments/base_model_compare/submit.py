"""usage: python submit.py RUN_ID WINDOW_SECONDS PROCS_PER_GPU DATASETS [extra decode args]"""
import shlex
import sys

from ray.job_submission import JobSubmissionClient

c = JobSubmissionClient("http://127.0.0.1:8265")
print("ACTIVE_JOBS", [j.submission_id for j in c.list_jobs() if not j.status.is_terminal()])
print("SUBMITTED", c.submit_job(
    submission_id=sys.argv[1],
    entrypoint=shlex.join(["python", "/root/data/bmc/scripts/run_node.py", *sys.argv[1:]]),
    entrypoint_num_gpus=8,
    entrypoint_num_cpus=32,
    runtime_env={"env_vars": {
        "PYTHONPATH": "/root/data/bmc/MOSS-Transcribe-Diarize:/root/code/verl/plugins/vibevoice_asr/src",
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}},
), flush=True)
