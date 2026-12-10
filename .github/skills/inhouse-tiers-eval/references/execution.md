# Selected-Tier execution and recovery

## Run isolation and binding

Create a new run root for a new evaluation; reuse the exact existing root for a
continuation. Save selection, catalog/reference hashes, target checkpoint,
effective configs/code pins, output prefix, allowed cluster/team/namespace,
priority, topology and ownership. Copy only selected catalog members into run
inputs. Do not copy historical pool UIDs, consumed resume receipts, successful
CPU markers or authorization files into a new lineage.

Current shared helpers have run-specific assumptions: `prepare.py` processes
every entry in its adjacent catalog, `preflight.py` reads adjacent request and
catalog files, `generate.py` writes repository presets, `audit_sources.py` has a
historical audit prefix, and `compare.py` reads its adjacent catalog. A filtered
planner output alone does not scope these programs. Read them, bind run-owned
inputs/output roots via reviewed parameterization or an isolated source snapshot
with the expected repository layout, and compose/verify resulting configs before
any publishing or submission. Never rewrite a shared catalog while another
worker uses it. Model changes require adapting preflight's model assumptions,
not bypassing them. Store the exact executed helper revision with the run.

For the established hardware recipe use one exact 2-node x 8-GPU pool per
selected Tier; full concurrency is 4 pools/64 GPUs. Confirm the request's
permitted capacity/priority and record it; skill invocation does not authorize
changing unrelated pools, training, timers or priority. Reuse only compatible,
owned capacity. Request a pool only if that Tier has no prior request, including
Pending ones. Other requested resource recipes need an explicit compatible
preflight rather than silently accepting a different topology.

## Preparation and independent readiness

Inspect state, exact systemd unit ActiveState/MainPID/**Job**, process command
identity, live children and advisory locks before starting or continuing work.
An active/queued owner outranks a stale state PID. Keep shared writes serialized;
do not race preparation, readiness, launch, collection or CPU workers.

1. Reuse SHA-verified existing published receipts. Do not repeat completed
   transfers, repair, VAD or manifest building. Verify every selected dataset;
   a single missing member blocks that Tier, not other ready Tiers.
2. Audit the exact source's TxFlow, UUID set/order as required, both reference
   strings, row locale, audio basenames, source byte/hash evidence and clip
   selectors/counts against pinned source metadata. MoE estimated byte size is
   an estimate, not immutable source-version identity. A changed reference is a
   provenance failure requiring diagnosis and authorization for revision.
3. Preserve originals on a reference revision; publish new owned metadata and
   parent manifests, keeping audio/order/boundaries fixed. Pin fresh source SHA
   and require full Tier re-audit. Cache binding checks both source and reference
   URIs. Never revive stale reference manifests during regeneration.
4. For genuinely missing audio use `transfer-to-orange` and exact selected
   source prefixes; keep native job receipts, no overwrite and secret-safe logs.
   A failed/unknown copy requires native-job diagnosis before continuation.
5. Generate segments only when absent and requested preparation requires them.
   Reuse MoE Smart VAD with recorded model/code/audio hashes (established defaults:
   30s general, 40s entity). Preserve existing clips, overlap, order and references.
   New boundaries are not proved identical to historical reference decoding.
6. Publish normalized parents immutably with full reference/segment/locale/count
   audits and exact SHA256 readback. Bind actual scoring locale, parent/segment
   counts and manifest SHA into the run catalog and config.

`audit_sources.py --run-root ROOT --tier TierN` and
`generate.py --inventory INVENTORY --tier TierN` support independent readiness
once bound as above. `prepare.py` has no Tier flag: never invent one or invoke it
on the full catalog for a subset. Advance each audited ready Tier independently.

## Admission, submit and collect

Follow run-asr-exp lifecycle checks. Fresh evidence must match exact pool UID,
team, image, authorized priority and 2x8 topology. A priority mismatch stops
scoped mutations for diagnosis; never edit priority or silently rebind the guard.
Audit every node's Ray jobs, processes, all 16 GPUs, placement groups,
reservations and planned/queued work. Pending admission is not a launch failure
and never authorizes duplicate pools or resume requests.

Sync exact code to both GPU nodes (including bpush when that is the supported
path), perform dependency-preserving editable setup and verify source pins.
Run the production loader/model/scorer preflight for all selected manifests and
every parent prompt/reference/clip/order/count. The shared `preflight.py CASE`
is the full-Tier template; script-hint or recovery preflights apply only to their
explicit lineages. Persist resolved configs and successful preflight evidence.
Use one unique submission ID per launched lineage. Record native acceptance;
if acceptance is unknown, reconcile native state before another submit.

Save exact Ray `SUCCEEDED` and terminal logs early, with a durable read-only
terminal watcher if supported. Full completion additionally requires every
expected parent/segment/dataset, references, prompt/no-context policy and native
metric counts. Preserve raw hypotheses unchanged. Copy to durable storage and
verify SHA256 readback. Record producer/blob/local hash matches only when each
was actually observed. External suspension never authorizes resuming completed
capacity merely to poll; use saved durable files and explicitly retain missing
producer-hash evidence. No partial score can be presented as complete.

## CPU verification and diagnosed recovery

Persist a CPU attempt receipt before work, incremental per-parent checkpoints
and complete-dataset checkpoints. Skip a successful verified CPU fingerprint.
For a running attempt inspect its owner and progress; do not launch another.
Replay production scoring on raw saved inputs and compare **every parent's
native integer counts**; write the final summary atomically only on full success.
Checkpoints must pin artifact/scorer/config identities before reuse.

On failure read the full traceback and exact native/local stage evidence.
Continue only after a minimal scoped fix and fresh ownership checks. Preserve
failed logs/receipts; do not restart failed service units blindly. A new service
for a diagnosed continuation must point to the existing artifacts/checkpoints
and run sequentially after predecessor ownership has ended. If failed work had
no persisted scores, disclose recomputation; never claim it was checkpoint reuse.

Do not normalize raw scoring text to make identity checks pass. Diagnose exact
Unicode differences separately; any justified canonical-equivalence exception
must be limited to proven parent IDs, keep raw scoring inputs unchanged and
still require native integer equality. Targeted decode retries need existing
authorization, exact missing-parent scope and a new lineage; preserve original
rows when constructing the audited full composite. Never bind a recovery to a
different Tier's hardcoded state.

## Pause and monitor completion

Durably collect GPU-needed outputs before pausing. Immediately before a supported
Brix pause recheck all nodes/jobs/GPUs/processes/placements/reservations/planned
work and ownership; never pause a shared/conflicting pool or capacity reused
by another active requested stage. Verify native suspended status and zero pods;
external suspension counts as observed state, not an action by this workflow.
CPU/report work can continue locally without resuming paused GPUs.

Use one current-chat timer for authorized unfinished execution. Save scheduled
delivery UTC and actual processing UTC separately; show user-facing times in
their timezone. On each tick inspect existing owners/receipts before mutations,
regenerate saved-score scope figures into a new pass directory and embed them.
Never race state writes while another stage holds its locks. Long CPU work may
span ticks: report progress rather than waiting indefinitely or duplicating it.
Track score/report/status observation and delivery independently. When all
selected results and reports are visibly delivered and exact resource pauses
are verified, disable only this monitor and remove only its unique cron marker.
