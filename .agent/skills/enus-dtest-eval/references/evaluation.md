# Execution and verification

For evaluations/rescoring, follow run-asr-exp for scheduler operations. Do not
copy old case-owned pool UIDs, submission IDs, timers or resume scripts.

Persist request state with model/checkpoint identities, effective configs and
overrides, code/scorer revisions, manifest SHA256s, expected IDs/counts, style,
English hint, context/decoder settings, unique submissions, exact resources,
output paths and reuse sources. Record observed/reported/delivered fingerprints
separately. On scheduled passes read enabled/cancelled state first; record
scheduled delivery and actual processing UTC separately. Do not revive old timers.

Use `eval_enus_dtest` as composition starting point. Standalone merged models
require no new LoRA adapter and training resume disabled. Inspect submitter
help/config; use the production evaluation entrypoint and explicit topology.

Before reusing completed data, match model, style, manifest/reference hashes,
boundaries, context policy and scorer provenance. A `chain_size=1` output counts
as no-context only after every saved previous_context is empty. A changed
scorer requires CPU replay, not decoding again.

Full-chain context uses previous generated text, not references/future text.
Audit exact max_history/max_terms, resets at parent/chain boundaries and every
saved previous_context. Context-disabled H0 must have no previous_context.

Preflight model/tokenizer/processor/audio loader, all manifests/prompts, metric
versions and thread-local scorer. Validate prompt budgets using actual tokens,
audio tokens, longest allowed clip and saved/generated-history replay. Reject
overflow; do not silently truncate audio, prompt or requested history.

For long history, prompt/model limits 65536/66304 with response768 were used
with chunked prefill and max_num_batched_tokens8192 on 1x8 GPU pools. This is
an example, not universal defaults: derive budgets for the model/hardware.
Avoid expanding token-batch memory with the full context limit and exhausting
memory in profile_run. Disclose compared cap/batching differences; prove caps
nonbinding before attributing changes to history alone.

Before unique submission: fresh exact pool UID/image/pod/jobs/process/GPU/
placement audit, bpush, dependency-preserving editable setup and production
preflight. No duplicate pool/resume requests while Pending. Submit ready
independent cases concurrently when parallel execution is requested/admitted.

Read scripts before use. Historical prepare/launch scripts often mutate state
or request capacity; adapt into new requests. Track current unique IDs and
archive failed predecessors. Diagnose full tracebacks and verify minimal scoped
fixes; RUNNING does not prove engine initialization passed. Preserve requested
task, checkpoint, context, priority and topology during recovery.

Capture terminal evidence while the exact submitted pod exists. Require native
Ray SUCCEEDED and full audits of parent IDs, references/entity annotations,
segments/audio boundaries, prompt/language, generated contexts, counts and
metric routing. Preserve original outputs; durable-copy and SHA256-readback
them. Missing native proof stays explicit: never resume completed capacity
merely to poll or re-decode saved outputs. User acceptance permits reporting
with that limitation, not inventing Ray success.

CPU replay raw saved hypotheses with the fixed scorer. Retain per-parent
dataset, stable id, segment count, reference/hypothesis SHA256 and TER/EER
counts. Pending/partial data cannot become a completed five-dataset mean.

Before completion pause, freshly audit every exact owned pool's jobs,
processes, GPUs, placements, reservations and planned work. Pause only eligible
capacity with the supported Brix operation; verify native suspended state.
Shared/conflicting capacity defers pause. Finish report delivery before
disabling only this request's monitor. Keep unfinished stages tracked.
