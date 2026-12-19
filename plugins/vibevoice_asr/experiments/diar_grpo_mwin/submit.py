"""usage: python submit.py RUN_ID MODE DATASETS [extra window_decode args]  (Ray job on the pod, 8 GPUs)
SHARD_SEED (P3-E0d reruns), MOSS_MODEL (P3v3 checkpoints) and MOSS_TD_MAX_AUDIO_S (long windows) in the
environment are passed on to run_node.py."""

import os
import shlex
import sys

from ray.job_submission import JobSubmissionClient

c = JobSubmissionClient("http://127.0.0.1:8265")
print("ACTIVE_JOBS", [j.submission_id for j in c.list_jobs() if not j.status.is_terminal()])
print(
    "SUBMITTED",
    c.submit_job(
        submission_id=sys.argv[1],
        entrypoint=(f"SHARD_SEED={int(os.environ['SHARD_SEED'])} " if os.environ.get("SHARD_SEED") else "")
        + (f"MOSS_MODEL={shlex.quote(os.environ['MOSS_MODEL'])} " if os.environ.get("MOSS_MODEL") else "")
        + (
            f"MOSS_TD_MAX_AUDIO_S={shlex.quote(os.environ['MOSS_TD_MAX_AUDIO_S'])} "
            if os.environ.get("MOSS_TD_MAX_AUDIO_S")
            else ""
        )
        + shlex.join(
            ["python", "/root/code/verl/plugins/vibevoice_asr/experiments/diar_grpo_mwin/run_node.py", *sys.argv[1:]]
        ),
        entrypoint_num_gpus=8,
        entrypoint_num_cpus=32,
    ),
    flush=True,
)
