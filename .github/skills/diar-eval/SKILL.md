---
name: diar-eval
description: Run and score a diarization / multi-speaker transcription evaluation under the shared asr-exp-results protocol (`_protocol/README.md`) - test sets, DER collar 0.25 s without overlap as the primary metric, cpWER/tcpWER/WER/ORC, baseline B0 - including data checks, the B0-style decode on a GPU node and CPU scoring with `recipe.phimm.analysis.diar`. Use for any VibeVoice / MOSS / RL diarization checkpoint comparison; use asr-analysis for the scoring modules themselves.
---

# Diarization Evaluation (protocol `_protocol/`)

The protocol is decided by the owner and lives in asr-exp-results `_protocol/README.md`
(test sets, metric settings, tools, B0 numbers, confirmed decisions). Read it first; do not
copy or change it here. Deviations must be labelled in the report. Error analysis method and
B0 breakdown: `_protocol/error-analysis.md`; reference scripts: `_protocol/scripts/b0-error-analysis/`.

## Protocol at a glance (see README for the authoritative version)

- Sets: DavidAI (primary, eval only), AMI dev (checkpoint selection), AMI-IHM / AMI-SDM,
  AISHELL-4, AliMeeting Test (+Eval) for generalisation. Prepared data paths: README section 1.
- Metrics: DER **collar 0.25 s, no overlap (primary)** with miss/FA/confusion; appendix DER
  collar 0, overlap included; WER, ORC-WER, cpWER, tcpWER collar 5 s; DavidAI also WDER (RL scorer).
- Inference: HF backend, FA2 bf16, greedy, batch 1, `max_new_tokens 32768`, loop recovery on,
  deterministic acoustic mean (B0). >= 2 seeds, report mean and range. Unparsable output counts
  as full miss/deletion, never dropped.
- Baseline B0 = `microsoft/VibeVoice-ASR @ d0c9efdb` + mean front end; compare against its
  README numbers only when the setup matches.

## Steps

1. **Check data before any GPU time.**
   - Every manifest row has a non-empty `text` field (AMI dev once lacked it and the run
     crashed after the first decode):
     `python -c "import json,sys; bad=[r.get('id') for r in map(json.loads,open(sys.argv[1])) if not str(r.get('text') or '').strip()]; print(len(bad), bad[:5]); sys.exit(bool(bad))" manifest.jsonl`
   - Reference RTTM / UEM / SegLST cover the same session IDs as the manifest; audio
     files exist and match the receipt sha256 (`node_setup.sh` does both).
2. **Decode on the node** (pattern of `submit_b0.py` / `run_b0.py`): private code copy, one
   duration-balanced shard per GPU, results synced to Blob after each shard.
   - A Ray job submitted with `entrypoint_num_gpus=0` (shared GPUs) gets an **empty
     `CUDA_VISIBLE_DEVICES`** and silently falls back to CPU. Pass the GPUs explicitly (B0 used
     `B0_GPUS=0,1,2,3` read by the runner, then `CUDA_VISIBLE_DEVICES=<one id>` per worker) and
     check the first log lines show the GPU.
   - Verify the node venv imports the decoder (`ENV_OK` line in `node_setup.sh`) before
     submitting; a missing package metadata killed every shard in 1 s once.
   - Ask before using a pool; this skill never creates, resumes or pauses pools.
3. **Score on CPU** (any machine) per dataset with the merged `details.jsonl`:
   ```bash
   python -m recipe.phimm.analysis.diar.meeting_eval --details scores/<run>/<ds>.details.jsonl \
     --reference-seglst prepared/<ds>/reference.seglst.json --reference-rttm prepared/<ds>/reference.rttm \
     --uem prepared/<ds>/reference.uem --language en|zh --lenient-parse \
     --qwen-eval-dir qwen2_audio_eval --output-dir scores/<run>/<ds>
   python -m recipe.phimm.analysis.diar.davidai_score --manifest davidai_test.src.jsonl \
     --out-dir scores/<run>/davidai-rl <name>=details:'scores/<run>/davidai-test.details.jsonl'
   ```
   Needs `meeteval==0.4.3`, `sacrebleu==1.5.1` and the pinned Qwen2-Audio `eval_audio` dir;
   missing pieces raise `MissingDependencyError`. Add `--no-speaker-limit` only for unlinked
   windowed systems (>20 speaker labels).
4. **Break the errors down** (optional, CPU):
   `python -m recipe.phimm.analysis.diar.error_breakdown --reference-rttm ... --uem ...
   --hypothesis-rttm scores/<run>/<ds>/hypothesis.rttm --scores scores/<run>/<ds>/scores.json
   --details scores/<run>/<ds>.details.jsonl --out-dir breakdown/<run>/<ds>`.
   Check `frame_vs_meeteval_seconds` is within a few seconds (10 ms grid).
5. **Report** in `asr-exp-results/<line>/runs/<exp>-<date>/` (template: `report-experiment`):
   main table = DER c0.25 no-overlap (+ miss/FA/conf), cpWER, tcpWER c5, WER, ORC per set,
   seed mean [range]; appendix DER c0 all; list looped/truncated sessions (AMI dev TS3004c
   alone moves cpWER 20 -> 25); run IDs, decode and score paths, verl commit, MeetEval version,
   normalizer; GPU hours. For paired significance between systems use `asr-analysis`
   (`bootstrap --counts` with per-session `errors/length` from `scores.json`).

## Regression check

The toolkit reproduces B0 DavidAI seed 0 exactly (DER c0.25 no-overlap 9.51, c0 all 36.55,
cpWER 11.37, ORC 11.28, RL WER 11.05 / WDER 0.96) and AMI-IHM end to end via `meeting_eval`;
see `asr-analysis` for the test command.
