---
name: run-asr-exp
description: Run, monitor and recover scoped ASR jobs on Brix with preflight, bounded job waiting, explicit resource cleanup and reproducible result reports.
---

# Run ASR Exp

Editing instructions or answering a status request is read-only. Remote execution
requires an experiment request and its resource scope. Keep unrelated pools,
EUR resources and other research lines outside that scope.

## 1. Record the spec

- [ ] Read [remote-development](../remote-development/SKILL.md), then resolve exact config, recipe, data, model/checkpoint, code revision, cluster/namespace, pool names, priority, topology, output roots and run/submission IDs.
- [ ] New workers default to `--agent codex`; use `--agent claude` only for tasks requiring unusually difficult debugging or analysis.
- [ ] Classify ablations before provisioning: same recipe, data and training steps as a baseline/main run, changing or removing one/few factors to measure their contribution rather than produce the main model. Same-batch control groups count even if the proposal says 2x8. **All ablations use 1x8 (1 node × 8 GPUs).** Main training uses its approved scale; inference evaluation uses 1x8.
- [ ] Specify GPU-hour budget, wall-clock estimate and a numeric stop-loss threshold. Record actual allocated GPU-hours, including setup/evaluation/idle time. Reaching the stop-loss stops this run through its exact submission ID and triggers reporting; exceeding budget needs direction before more compute.
- [ ] Name permitted pools and excluded pools individually. Before opening capacity, inspect `team-moonfire-speech` quota; use normal scheduler admission at the approved priority. Preserve explicitly requested no-preemption restrictions.
- [ ] Training includes final checkpoint export, full OpenASR evaluation and an Excel comparison unless explicitly disabled. Other requests keep their stated scope. Read [openasr-pipeline.md](references/openasr-pipeline.md) for these stages.

**Done:** durable spec contains resource names, stage boundaries, budget/stop-loss,
recovery permission, final training target `T` and result directory.

## 2. Prepare and preflight

- [ ] Compose Hydra and save effective settings, including target steps/epochs, validation/save cadence, resume policy, LoRA rank/alpha, data mix and local/blob roots.
- [ ] For training, persist the absolute final optimizer step `T`. For additional updates, first verify starting step `S`, then set `T=S+updates`. Check dataloader/epoch bounds can reach `T`, and `val_only` is disabled. Preserve `T` across recovery.
- [ ] Inspect ownership, reservations, planned work, Ray jobs and all GPU pods before reusing capacity. Idle GPUs alone do not prove availability. Resume only an explicitly scoped, eligible pool.
- [ ] Sync with `bpush`, record its snapshot SHA (dirty snapshots can differ from local HEAD), and run **preflight before every submission**:

```bash
bpush <POOL>
python .github/skills/remote-development/scripts/preflight.py \
  --pool <POOL> --snapshot <BPUSH_SNAPSHOT_SHA> --nnodes 1 --gpus 8
```

Use `--fix` to repair editable registration after resume. With intentional
`trainer.logger=[console]`, pass `--logger console`; otherwise configure W&B
using the Secret-based instructions in `remote-development`.
Read [known-pitfalls.md](references/known-pitfalls.md) before long-audio or
0-GPU Ray-driver evaluation.

**Done:** every pod imports `/root/code/verl`, matches the snapshot, advertises
sufficient Ray GPUs, and has the selected logger environment.

## 3. Submit, wait and enforce limits

Use the ASR submitter from the synced checkout, preserving explicit config paths
and overrides (`--evaluate` for evaluation):

```bash
picker brix ssh -c prod-westus2-cw-6 -n boren <POOL> -- \
  'bash -lc "cd /root/code/verl && python plugins/phimm/submit.py --submission-id <UNIQUE_ID> <OVERRIDES>"'
python .github/skills/remote-development/scripts/wait_job.py \
  --pool <POOL> --submission-id <UNIQUE_ID> > <RUN_DIR>/wait.log 2>&1 &
```

- [ ] Verify the actual job entrypoint, effective config, runtime topology and first completed optimizer updates; save Ray/W&B links and logs.
- [ ] In Orca, the worker owns the background waiter. For periodic status messages, the dispatching bot uses Orca automation; workers do not install `schedule-current-thread` cron timers. Keep existing desktop schedules untouched.
- [ ] Follow [monitor-recover.md](references/monitor-recover.md) for health checks, budget enforcement and minimal authorized recovery. A terminal job below `T` is an early exit even if Ray reports `SUCCEEDED`.
- [ ] Record new IDs and checkpoint load evidence after recovery. Keep reported validation and observed validation separate; replayed rows are not new progress.

**Done:** training requires Ray `SUCCEEDED`, completed optimizer steps reaching
`T`, final validation and complete checkpoint shards/uploads. Evaluation requires
Ray `SUCCEEDED` plus final metrics and detail artifacts for every requested dataset.
Export requires verified conversion, assets, readability and durable upload.

## 4. Collect, compare and report

- [ ] Write `/home/boren/code/asr-exp-results/<线名>/runs/<实验>-<日期>/`; update that line's `README.md` and `INDEX.md`. Before pushing results, pull with rebase.
- [ ] Every reported number carries its run ID and result path. Save exact configs, code/snapshot SHA, submission lineage, checkpoint step/URI, coverage, metrics/detail artifacts and actual GPU-hours.
- [ ] Record scorer and normalization versions. Scores before/after normalization change `de22ea9a` cannot be compared directly; rescore with a shared version first.
- [ ] Use [asr-analysis](../asr-analysis/SKILL.md) for paired bootstrap confidence intervals, pairing by the same recording/session IDs. Report metric delta, CI level, resampling unit/seed, coverage and tool revision. Missing paired evidence is a report limitation, never an invented CI.
- [ ] Follow the research line's report template. Use [openasr-report](../openasr-report/SKILL.md) for enabled final Excel comparisons and [report-experiment](../report-experiment/SKILL.md) for requested report packages.
- [ ] Routine updates use concise text/tables; [evaluation-overview.md](references/evaluation-overview.md), Excel screenshots, curves and Obsidian handoff are optional unless requested. Use the line's visual style; no mandatory Contig5 H4 palette.

**Done:** report includes purpose/config differences, main table with paired CI,
conclusion, scorer version, run IDs/paths, remaining limitations and GPU-hours.

## 5. Pause only the explicit, finished resource

The owner authorizes a worker to pause pools individually named in its spec
after its job reaches a terminal state, including failure or stop. Save artifacts
first, finish dependent stages or run them on separately authorized resources,
and rule out shared reservations/planned work before enabling automatic pause.
Use a plain waiter between dependent jobs; never pause capacity needed next.
For the final job using a pool, start the waiter with:

```bash
python .github/skills/remote-development/scripts/wait_job.py \
  --pool <SPEC_POOL> --submission-id <FINAL_JOB_ID> --then-pause <SPEC_POOL>
```

The tool checks all Ray jobs and every pool pod for GPU compute processes,
pauses only that exact name, and verifies control-plane `Paused`. It cannot
observe human reservations or make check-and-pause atomic: use it only on
exclusively assigned capacity. Record pending cleanup when any check fails.
Exit codes: `0` succeeded, `1` failed/stopped, `2` monitoring/control-plane error,
`3` terminal job reached but pause blocked/unverified. JSON keeps job state and
pause outcome separate. A failed experiment can still have successful cleanup.

**Done:** every named resource is verified `Paused` or has an evidenced
keep-running/shared-use exception; job success and pause success are reported separately.
