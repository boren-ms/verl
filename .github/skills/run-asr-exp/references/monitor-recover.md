# Monitoring and scoped recovery

## Start one worker-owned waiter

1. Persist exact config, snapshot SHA, cluster/namespace, pool, submission ID,
   run lineage, budget/stop-loss, recovery boundary, target `T`, resume step and
   required end condition in the run directory.
2. After every submission, start `remote-development/scripts/wait_job.py` in
   the worker's background terminal; retain its PID, log path and exit code.
   Use `--then-pause <SPEC_POOL>` for the last job on an exclusively assigned
   pool after preserving artifacts and ruling out reservations/dependent work.
3. Use one pipeline state record across phases. Replace the tracked submission
   after a verified recovery, retaining the old ID and failure evidence.
4. If periodic reports are needed, the dispatching bot creates Orca automation.
   Orca bot/workers do not use `schedule-current-thread`, local cron or
   `codex queue`. Existing desktop schedules are outside this workflow.

**Done:** a running waiter is attached to the exact submission; queued messages
or a successful submit command do not prove monitoring ran.

## Each health pass

- Read live Ray status, current logs, completed optimizer updates, checkpoints
  and uploads, participating pods, GPU processes and resource health.
- Compare elapsed allocated GPU-hours and projected remaining cost against
  budget and stop-loss. Stop only the exact scoped job at its approved limit;
  record failure/stop evidence and perform eligible cleanup.
- Save last completed optimizer, validation and complete checkpoint steps
  separately. Initialization, replayed rows and evaluation step zero do not
  count as new optimizer progress.
- Report core metrics when available: reward/score, loss, KL, entropy, gradient
  norm, learning rate, non-finite values and dataset `val-core/*/p_err/mean@1`
  or `val-aux/*/p_err/mean@1` at their real validation steps.
- Report meaningful deltas, changed risks and next action using concise text
  or tables. Excel screenshots, trajectory plots, PDF and Obsidian are optional
  unless requested; use the research line's format and palette.
- Newly completed validation can refresh a requested `report-experiment`
  package. Keep observed/reported cursors keyed by lineage, submission, step,
  dataset, namespace and artifact fingerprint. Replayed data is not new data.

**Done:** current identities, progress, GPU-hours, artifact paths and outstanding
risks are durable. A quiet interval alone does not establish a stall.

## Minimal authorized recovery

1. Establish failure from live terminal state and complete traceback, or a
   stall from repeated observations plus process/GPU evidence.
2. Diagnose code/data/environment/capacity causes; read
   [known-pitfalls.md](known-pitfalls.md). Apply the smallest verified fix within
   the approved recipe, data, reward, priority, topology and resume policy.
3. Run preflight again after sync. Verify no competing live submission before
   submitting a replacement with a new ID and restarting the waiter.
4. Keep target `T` fixed. Require checkpoint load evidence for model, optimizer
   and required dataloader state; after restoring `S`, remaining work is
   `max(0, T-current_step)`, not another `T` updates. Do not silently restart
   from zero or change recipes when a valid resume state is unavailable.
5. A terminal job below `T` is an early exit even when Ray says `SUCCEEDED`.
   Record a blocker if recovery requires a semantic change or exceeds budget.
   Retain read-only tracking; do not mutate unrelated jobs.

**Done:** recovery records old/new submission IDs, failure, fix, snapshot,
checkpoint boundary and the first genuinely new completed update.

## Terminal state and cleanup

- Apply the stage-specific completion criteria in [SKILL.md](../SKILL.md).
  Terminal Ray state alone does not prove training/evaluation completeness.
- Preserve metrics, logs, checkpoints and detail outputs outside ephemeral
  pod storage. Finish or stop only this pipeline's optional prefetch process.
- For a final job, the waiter may pause its explicitly named pool after any
  terminal state, including failure/stop, when all occupancy checks pass.
  Active/pending jobs, GPU processes, missing pod inventory or unknown state
  block pause. Shared reservations and planned work must be checked by the
  worker before passing `--then-pause`.
- Report job outcome separately from control-plane-confirmed `Paused`.
  Exit `3` means terminal job evidence exists but cleanup is blocked/unverified;
  save the reason and recheck with fresh evidence, never bypass the guard.
- Close monitoring after all scoped stages and durable reports are complete,
  and resources are paused or carry an evidenced keep-running exception.
  Never resume a completed pool merely to poll it.
