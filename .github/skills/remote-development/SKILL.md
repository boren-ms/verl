---
name: remote-development
description: Create, resume, connect to, or develop on a remote Brix GPU node. Use for Brix devbox lifecycle, remote setup, dependency installation, and remote development or testing; use run-asr-exp for a managed ASR Ray job.
---

# Remote Development

Manage a Brix development node and run scoped development work on it. When
asked only to edit this skill, do not create, resume, connect to, or modify a
remote node.

## Context and boundaries

The usual context is cluster `prod-westus2-cw-6`, namespace `boren`, local repo
`/home/boren/code/verl`, and remote repo `/root/code/verl`. Verify current state
instead of relying on an old report.

- Use `picker brix ssh`; never raw `ssh`, `scp`, or `picker brix tmux`.
- Edit code locally and send it with `bpush`; avoid remote source edits.
- Use `bbb` through Azure Blob for non-code files.
- Do not pause, delete, restart, or otherwise alter unrelated pools.
- Preserve the requested cluster, topology, priority, team, image, packages, and test
  scope unless the user authorizes a change.

## Local tools and startup configuration

Use `picker` as the current CLI name (`orng` is its compatibility name).
`picker brix` runs the bundled Brix binary; it does not replace Python `rcall`.
For a requested TorchFlow devbox, use `picker venv run twdev ...` with a
working managed OpenAI environment; native single-node ASR pools use the
launcher below and do not need local Python `rcall` or `twdev`.
Inspect that environment before provisioning; a monorepo package-discovery
failure is a local launcher problem, not a cluster-capacity failure.
`picker brix create -o json` still applies the workload in the installed CLI;
do not use output formatting as a dry-run or execute probes with a real pool
name unless creation is authorized.

For the TorchFlow/rcall launch path, local `~/.rcall_config.py` uses `EXTRA_SETUP` to register synced rayfract
with `/opt/oai/bin/python3 -m pip install --no-deps --no-build-isolation
-e /root/code/openai/distributed/rayfract` when that directory exists. Preserve
existing setup and propagate installation failure. Verify the launch actually
loads this config: project image configs may require
`skip_rcall_user_config=true` and explicitly load the user config themselves.
The generated local file may be overwritten by laptop bootstrap.
For that managed path, keep the image owner's TorchFlow setup guard and editable plugin registration;
do not reinstall baked runtime dependencies. This setup precedes the rcall
entrypoint; ASR submission to an already running Ray cluster is a separate step.

## Resolve or provision the node

Use the supplied node/pool name. For existing-node work without one, list
matching pools and ask only if the target remains ambiguous. For a requested
new node, these are defaults unless the user specifies otherwise:

| Parameter | Default |
| --- | --- |
| name | `verl-n1-i<I>`; smallest unused nonnegative `I` |
| cluster / namespace | `prod-westus2-cw-6` / `boren` |
| pods / GPUs per pod | `1` / `8` |
| priority / team | `team-critical` / `team-moonfire-speech` |
| image / launch config | Immutable digest and launch configuration from the selected pool or its verified build receipt |

The former `docker/remax` build helpers and root quick installer were removed.
For new devboxes, locate the current image build and launch configuration in
its owning checkout (for Orange builds, the dedicated bootstrapping branch).
Verify its source revision, immutable image digest and setup hooks before use.
Existing pools retain their configured image. Do not select an arbitrary latest
tag or rebuild an image as part of ordinary development.

Inspect all matching states, including suspended pools:

```bash
picker brix pools -a -c prod-westus2-cw-6 -n boren 'verl-n*'
```

Create or resume an authorized case-owned pool through normal scheduler
admission at the requested priority. Scheduler-managed preemption under existing
cluster policy is allowed; do not require a separate no-preemption audit,
cluster-wide Pod inventory, or physically idle GPU proof before the request.
Honor an explicit user no-preemption restriction when present. Keep the request
pending when capacity is unavailable, and inspect allocated pods before running
the workload. This does not authorize manually changing unrelated pools or
shared scheduling policies.

If the exact authorized pool exists and is Paused/suspended, resume it and poll
until Ready; do not create a duplicate. For Assigning, Pending, or starting
pools, inspect scheduling/events and wait; do not repeatedly resume or recreate
them. Diagnose failed pools before changing them:

```bash
picker brix resume -c prod-westus2-cw-6 -n boren <POOL>
picker brix pools -a -c prod-westus2-cw-6 -n boren <POOL>
```

For a fresh single-node ASR Ray service, prefer the native launcher:

```bash
python .github/skills/remote-development/scripts/create_asr_pool.py \
  --name <UNUSED_POOL> --image <VERIFIED_IMAGE@sha256:DIGEST> \
  --output /tmp/asr-workload.json --apply
```

Without `--apply`, this helper only writes JSON. With `--apply`, it checks for
an existing pool in all states, snapshots the current checkout under its
canonical repository name, and applies `picker brix create --from` with an
explicit image, quota, priority, eight GPUs, a Ray head/dashboard, and a
memory-backed `/dev/shm`. The default Ray object store is 10 GiB. Keep the
image's Python/Ray versions and adjust explicit resource options when requested.
Native startup does not execute local rcall `EXTRA_SETUP`; this image supplies
the Ray dependencies, and current verl/audio/recipe packages are registered
after sync. It does not need TorchFlow's `rayfract` launcher for plain Ray.
Explicitly select only the required repositories: the current ASR workflow
needs `verl`, not an OpenAI or MoE checkout. Do not add TorchFlow/rayfract
installation commands or setup guards to native startup. The `RCALL_*`
environment names in the native helper provide compatibility metadata; they
do not imply a Python `rcall` dependency.

When asked to remove a legacy OpenAI dependency from an existing native pool,
first verify its identity and that no active jobs or reserved work would be
interrupted. Remove the installation commands from both the owning Workload's
pool-template entrypoint and the live Pool's entrypoint; changing the Workload
alone may leave the Pool's old entrypoint in place. Remove `openai` from that
pool's Git resource while preserving the `verl` snapshot. Uninstall only the
editable TorchFlow/rayfract packages pointing into the checkout, check for
unsaved source changes, and remove the checkout. Restart only the authorized
pool's container, then verify both persistent entrypoints, repository selection,
checkout absence, image identity and actual Ray readiness after restart.

Use `picker venv run twdev create-ray-devbox` when the requested workflow
needs TorchFlow/Beam-managed launch behavior, especially multi-node setups.
Inspect its supported options and the image owner's launch configuration;
preserve the normal network, storage and infrastructure settings, TorchFlow
setup guard and required plugin registration without replacing live Ray.
Do not substitute plain Ray for requested TorchFlow semantics.

Poll at a reasonable interval until Ready or a scheduling/error condition
requires user action. Report the exact pool, cluster, status, and GPU topology.
For a new pool, inspect the pod with `kubectl --context prod-westus2-cw-6 -n
boren get pod <POOL>-0 -o json`; find the `main` container by name and confirm
its configured image and actual `imageID` match the selected digest. Resuming
an existing pool retains its image; inspect and report it rather than silently
replacing or recreating the pool to adopt the new default.

## Sync and execute

Push the current repo or worktree, wait for completion, then run all remote
commands in a login shell:

```bash
BRIX_AVAILABLE_CLUSTERS=prod-westus2-cw-6 bpush <POOL>
picker brix ssh -c prod-westus2-cw-6 -n boren <POOL> -- \
  'bash -l -c "cd /root/code/verl && <COMMAND>"'
```

`bpush <POOL>` wraps `picker brix git push` with `--repositories <repo>` and
`--path <repo>=<checkout>`, preserves the canonical repo name for worktrees,
and targets `/root/code/<repo>`. It may be a shell function or an executable
(`~/.local/bin/bpush` here); check `command -v bpush` before assuming an
interactive shell is required. Scope `BRIX_AVAILABLE_CLUSTERS` to the requested
cluster so a matching pool elsewhere is not synced. It includes non-ignored
untracked files and dirty tracked changes; do not stage or commit unrelated
local changes just to sync. Use Picker's official wrappers; check `picker version`, `picker brix version`, and
`command -v bpush`. Do not fall back to obsolete standalone Brix binaries.

Wait for the pool to have a Ready pod before treating a successful `bpush` as
proof of synchronization: it can return success with `currentReplicas: 0`
while a new pool is still starting. Once connected, verify the remote
`git rev-parse HEAD` matches the snapshot commit reported by `bpush` (dirty
local changes produce a snapshot SHA distinct from local HEAD).

Use an existing compatible GPU environment. On every participating GPU node,
register the synced source without replacing runtime dependencies:

```bash
uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio
```

Run from `/root/code/verl` in a login shell. Check the actual environment's
versions/imports first and diagnose missing dependencies separately. The ASR
submitter sets source paths for its driver and workers, but editable registration
is still needed for Hydra plugin discovery. Do not replace Ray in a running
cluster. Verify an import, targeted test or generated artifact as appropriate.

Native pools do not inherit W&B credentials from local rcall config. Use
`WANDB_BASE_URL=https://msaip.wandb.io` and `WANDB_ENTITY=genai`; the public
endpoint can be unreachable and the default entity can be read-only.
Supply `WANDB_API_KEY` through an existing namespace Secret reference, never
literal saved JSON or logs. See [job-tools.md](references/job-tools.md) for
the environment example and console fallback `trainer.logger=[console]`.
Verify `trainer.project_name`; `WANDB_PROJECT` alone does not override it.

Before **every submission**, run `scripts/preflight.py --pool <POOL>
--snapshot <BPUSH_SNAPSHOT_SHA> --nnodes <N> --gpus <GPUS_PER_NODE>` locally.
It checks every pool pod, editable source, snapshot, Ray GPUs and W&B presence;
`--fix` repairs editable registration after resume. After submission, use
`scripts/wait_job.py --pool <POOL> --submission-id <ID>`. For final jobs on
exclusively assigned pools named in the worker spec, add `--then-pause <POOL>`.
Read [job-tools.md](references/job-tools.md) for exact commands, exit codes,
mock-only verification and occupancy limits. Use `run-asr-exp` for submission.

## Validate the image when requested

A request for a fresh node requires an unused pool name, including paused pools
in the name audit. Do not reuse an existing running or paused pool for that
request. Keep the new node available after validation unless cleanup was
requested; image-only validation does not start the ASR training pipeline.

Save pod UID, node, main-container imageID, readiness and restart count before
and after validation. Run the current build owner's GPU verifier against baked
source before installing editable code, then repeat against the synced checkout.
Prefer the verifier baked into the exact selected image when cached build
sources disagree; record its package pins and source identity rather than
changing the runtime to match an old verifier. Check both Brix readiness and
Ray readiness: SSH can succeed while startup is still installing editable
packages. Require Ray to advertise the requested GPUs and use `/dev/shm`
for its object store, then exercise kernels, Ray workers and NCCL.
For ASR readiness, also import the current ASR recipe and audio plugin,
compose the selected Hydra config, and run a model-independent reward check.
Hydra config directories without `__init__.py` need `initialize_config_dir`
with their resolved absolute path, not `initialize_config_module`. Keep this
validation correction separate from runtime/source package changes.
Use the verifier and NCCL probe from that verified build checkout; the former
repository probes were removed. Test all allocated GPUs and cross-node
communication for a multi-node request. Save version, import, GPU kernel,
Ray-worker and NCCL results through `bbb` before cleanup. Source setup must not
mask a broken baked image, and environment checks do not prove model quality.

After source setup or a startup dependency change, submit a small, uniquely
named ASR smoke job through Ray's JobSubmissionClient. Exercise the current
recipe import, Hydra config composition, HF/vLLM audio plugin registration,
model-independent multilingual reward checks, and a GPU computation with
backward. Require Ray `SUCCEEDED` and the expected check output, and save the
submission ID and logs. Verify Ray separately advertises all requested GPUs;
a one-GPU smoke job does not test all devices. Report this as basic ASR
readiness: it does not load a full ASR model, decode audio, perform an ASR
optimizer step, or verify W&B logging. A smoke-only request does not authorize
starting the training/evaluation pipeline.

## Network and file transfer

Brix nodes may lack public internet access: do not assume PyPI or external Git
is reachable. If needed, obtain a wheel or artifact locally, stage it through
Blob, then install or consume it on the node.

Use `bpush` for code. Use `bbb cp` or incremental `bbb sync` for data, wheels,
configs, checkpoints, logs, and results via:

```text
az://orngwus2cresco/data/boren/data/verl/
```

Examples:

```bash
# Local -> Blob -> remote
bbb sync /local/files/ az://orngwus2cresco/data/boren/data/verl/files/
picker brix ssh -c prod-westus2-cw-6 -n boren <POOL> -- \
  'bash -l -c "bbb sync az://orngwus2cresco/data/boren/data/verl/files/ /root/data/files/"'

# Remote -> Blob -> local
picker brix ssh -c prod-westus2-cw-6 -n boren <POOL> -- \
  'bash -l -c "bbb sync /root/data/results/ az://orngwus2cresco/data/boren/data/verl/results/"'
bbb sync az://orngwus2cresco/data/boren/data/verl/results/ /local/results/
```

Before a large transfer, verify source, destination, expected contents, and
available space. Do not use deletion/mirroring options unless explicitly
requested.

## Cleanup when requested

For a temporary node the user asked to delete, save evidence first, recheck
the exact pool's UID against the one recorded at creation, then delete only
that pool (no wildcard):

```bash
picker brix delete -c prod-westus2-cw-6 -n boren -y <POOL>
```

Confirm the Pool and its owned pods are gone; a successful delete request is
not proof that GPU resources were released. Pausing retains the Pool and is
not equivalent to deleting it. Do not delete the underlying shared physical
GPU host or any unrelated pool. If validation fails, still clean up this
temporary pool when deletion was requested, after saving failure evidence.

## Report

State the node/pool, cluster, readiness/topology, selected and actual image,
code revision or sync result,
commands run, dependency outcome, and verification result. Keep the report
concise and distinguish remote changes from local source changes.
