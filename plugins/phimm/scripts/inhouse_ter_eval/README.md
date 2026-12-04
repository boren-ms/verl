# EN-US TER evaluation supplement

This case compares three settings: exact 2611s3a `40_merged` without context,
Final2082 without context, and Final2082 with generated text history2/full chains.
It preserves DisplayTranscription, the display prompt plus English language hint,
and existing segment boundaries. The native metric is disfluencytolerant TER 2.22.1.

For this request, decode **only Conversation and Dictation**. Meetings, Product,
and Shiproom already have audited compatible results. Reuse those artifacts;
Final2082 chain1 is reusable as no-context only after verifying that all saved
previous contexts are empty. Do not execute obsolete full-suite plans.

Prepare and compose configs, validate all five manifests, and write commands
without launching GPU jobs:

```bash
uv run --no-project --python /home/boren/.virtualenvs/openai/bin/python python \
  plugins/phimm/scripts/inhouse_ter_eval/prepare.py --case three \
  --missing-only --check-data --output-dir /absolute/path/to/new-plan-directory
```

Run `prepare.py --help` for the exact CLI options. The managed active pipeline
is recorded in
`/home/boren/code/verl/tmp/run_openasr_exp/inhouse_ter_threeway_20261202/state.json`.
Its launcher checks exact resource ownership, native jobs and production
preflight before the unique Ray submission. Never submit the generated command
again if its submission ID already exists. `preflight.py CASE` is run on the
assigned remote node after dependency-preserving editable setup.

After exact native Ray `SUCCEEDED`, read-only verification combines the two
new outputs with three reused outputs:

```bash
uv run --no-project --python /home/boren/.virtualenvs/openai/bin/python python \
  plugins/phimm/scripts/inhouse_ter_eval/verify.py \
  --plan /absolute/path/to/missing_only/CASE/plan.json \
  --old-root /home/boren/code/verl/tmp/run_openasr_exp/inhouse_eer_split_final2082_20261201 \
  --result-root /absolute/path/to/artifacts/CASE/val_data_gen \
  --ray-evidence /absolute/path/to/exact-native-job.json \
  --output /absolute/path/to/summaries/CASE.json
```

All five datasets must pass reference, ordered audio path, prompt, context,
coverage and native count checks. Expected coverage is 165 parents / 3575
segments per setting. The primary aggregate is **sum(native TER errors) /
sum(native TER count denominator)**, not an equal-weight dataset mean. Raw
counts and the explicitly labeled equal-weight mean are retained for audit.
Verification never edits hypotheses or saved contexts.
