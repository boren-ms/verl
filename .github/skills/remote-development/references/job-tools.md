# Submission checks, waiting and cleanup

Run these scripts locally from the repository root with Python 3.12. They use
`picker brix ssh` in a login shell, `ray` or its Python module fallback,
and the selected cluster/namespace. Pod inventory uses read-only `kubectl`
and exact `Pool` owner references; unknown inventory/state fails closed.

## Before every submission

```bash
bpush <POOL>
python .github/skills/remote-development/scripts/preflight.py \
  --pool <POOL> --snapshot <BPUSH_SNAPSHOT_SHA> --nnodes 1 --gpus 8
```

Use the snapshot SHA printed by `bpush`, which can differ from local HEAD for
a dirty checkout. The check runs on every pool pod, requires `verl.__file__`
under `/root/code/verl`, exact remote HEAD and Ray total GPUs ≥ nnodes × gpus.
`--fix` repairs only editable registration with:

```bash
uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio
```

It never changes the remote revision. Source mismatch or missing/unready pods
blocks submission. Rerun after resume or sync; do not treat an old pass as valid.
Exit `0` is passed, `2` is failed. No model or GPU computation is performed.

## W&B environment

Native-pool evidence: `asr-exp-results/ctx-mseg-rl/runs/g1-random-local-2026-12-11/README.md:38`.
Configure the workload's main-container environment using the namespace's
existing approved Secret name/key; these placeholders are not literal values:

```yaml
env:
  - name: WANDB_BASE_URL
    value: https://msaip.wandb.io
  - name: WANDB_ENTITY
    value: genai
  - name: WANDB_API_KEY
    valueFrom:
      secretKeyRef:
        name: <EXISTING_NAMESPACE_SECRET>
        key: <WANDB_API_KEY_SECRET_KEY>
```

Use the owning workload schema to map this Kubernetes container example;
do not place the key in JSON, tracked files or command arguments. Preflight
reports only presence booleans. Presence does not prove endpoint reachability
or project write permission: verify the actual run initializes successfully.
The tracker uses `trainer.project_name`, so set that effective config too.
If credentials, endpoint or permission are unavailable, explicitly submit with
`trainer.logger=[console]` and run preflight with `--logger console`.

## After every submission

```bash
python .github/skills/remote-development/scripts/wait_job.py \
  --pool <POOL> --submission-id <ID> > <RUN_DIR>/wait.log 2>&1 &
```

The worker owns this background process and checks its log/exit code. `--interval`
defaults to 30 seconds; each subprocess is bounded to 90 seconds.
After `--max-failures` consecutive SSH/status failures (default 3), query
`picker brix pools -a` and exit nonzero, including when paused or absent.
Malformed/ambiguous status also counts as failure. Read stdout and stderr;
the final JSON records terminal state and process exit code for chaining.

| Exit | Meaning |
| --- | --- |
| 0 | Ray `SUCCEEDED`, optional pause verified |
| 1 | Ray `FAILED` or `STOPPED`, optional pause verified |
| 2 | Monitoring or control-plane error; terminal state unknown |
| 3 | Terminal state known but requested pause blocked/unverified |

For the final job using an exclusively assigned pool individually named in
the spec, start the waiter with `--then-pause <POOL>`. It must equal `--pool`;
patterns and annotation matching are forbidden. A terminal failed/stopped job
can also be cleaned up. Preserve outputs and rule out planned work first.
The tool runs `ray job list` and obtains structured states from the same head's
Ray SDK (`http://127.0.0.1:8265`) to check active/pending jobs, queries
GPU compute processes on **all** pool pods, rechecks membership, pauses the
exact name and confirms control-plane `Paused` within bounded attempts.
Already paused is idempotent. Missing or contradictory evidence blocks pause.
Human reservations are outside Ray, and checks cannot be atomic with pause:
never enable this on shared capacity or between dependent pipeline stages.

Orca workers wait themselves; periodic user reports belong to the dispatching
bot's Orca automation. `schedule-current-thread` is only for Codex desktop
threads. Do not alter existing local cron/thread schedules during this workflow.

## Local verification without remote operations

```bash
python -m unittest discover -s .github/skills/remote-development/scripts -p 'test_*.py' -v
python .github/skills/remote-development/scripts/wait_job.py --help
python .github/skills/remote-development/scripts/preflight.py --help
```

Tests mock all Brix/control-plane/GPU queries. Do not run these scripts against
a real pool for an instruction-only change; `--fix` and `--then-pause` mutate
remote state when explicitly used during authorized experiment execution.
