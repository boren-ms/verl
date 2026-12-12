---
name: asr-analysis
description: Offline (CPU-only) analysis of finished verl ASR / diarization evaluations with `recipe.phimm.analysis` - paired bootstrap CIs, D/S/I breakdown, cut-distance (E5) bins, long-form rescoring (seam dedup / overlap merge), MeetEval DER/cpWER/tcpWER, DavidAI scoring and frame-level diarization error breakdown. Use when a report needs significance, error types or diarization numbers from existing `val_data_gen` / `result_details` / RTTM outputs. Does not decode, launch jobs or touch pools.
---

# ASR Analysis Toolkit

All tools live in `plugins/phimm/src/recipe/phimm/analysis/` (module docstrings name the source
branch/commit of each merged implementation). Every module has a CLI:
`python -m recipe.phimm.analysis.<module> --help`. CPU only; never re-decode to analyse.

## Which module answers which question

| Question | Module | Main output fields |
|---|---|---|
| Is A better than B? (CI on WER difference) | `bootstrap` | `baseline,target,corpus,baseline_wer,target_wer,delta_pp,ci95_lo_pp,ci95_hi_pp,relative_werr,werr_ci95_lo/hi,significant`; `corpus=mean` = equal-weight corpus mean |
| Which error type moved? (official D/S/I) | `dsi` | `dsi_units.csv` (`D,S,I,errors,n_ref,matches_stored`), `dsi_summary.csv` (`WER,D/S/I_per100`) |
| Are errors concentrated near segment cuts? (E5) | `cutbin` | `cut_distance.csv` (`scope,model,distance,N,D,S,I,errors_per100`); bins `0-1,2-3,4-7,8-15,>=16` |
| Long-form: concat vs seam dedup vs overlap merge, rescore + CI + E5 | `longform` | `results.<variant>.<corpus>.{wer,n_err,n_ins,n_del,n_sub}`, `vs_baseline` rows, `e5_bins`, `audit`, `rescoring_mismatches_vs_stored` |
| Meeting DER / cpWER / tcpWER / WER / ORC | `diar.meeting_eval` | `summary.json`, `scores.json` (`metrics.*`, `der.collar{0,0.25}_{all,nooverlap}`, `audit`) |
| Strict DER only (MeetEval md-eval, collar 0 / 0.25, overlap included) | `diar.der` | `der.json` |
| DavidAI test set (RL scorer + MeetEval + official-scorer inputs) | `diar.davidai_score` | `scores.json` (`rl_scorer`, `meeteval_der`, `meeteval_wer`, `audit`) |
| Where does DER come from? miss/FA/confusion by session, 30 s window, overlap, speaker count | `diar.error_breakdown` | `per_session.csv`, `per_window30s.csv`, `fa_intervals.csv`, `summary.json` |

Diarization protocol (test sets, DER collar 0.25 s no-overlap as primary, baseline B0): use the
`diar-eval` skill.

## Input formats

- `val_data_gen/<corpus>/<step>.jsonl` (training validation / `main_asr_eval`): one row per
  parent recording with `asr_detail` (JSON string: `segment_outputs`, `asr_segments`,
  `reward_model.ground_truth`, `extra_info.parent_audio_path`), `n_err`, `n_ref`,
  `asr_data_source`. Unit = parent recording. Paths may be local or `az://` (needs `blobfile`).
- `result_details.jsonl`: rows with `id`/`audio_file`, `ref`/`hyp` (or `gts`/`clean_output`) and,
  for `bootstrap`, stored `n_err`/`n_ref`.
- Counts table for `bootstrap --counts`: CSV/JSONL with `system,corpus,unit,errors,n_ref`
  (rename with `--system-col/--unit-col/--errors-col/--nref-col`).
- Diarization: decoder `details.jsonl` (`id`, `raw_response`, `truncated`, `loop_recovery`),
  reference RTTM + UEM, reference SegLST (`session_id,speaker,start_time,end_time,words`).

## Steps

1. Pin the code: `git -C /root/code/verl rev-parse HEAD` (or local checkout) and install
   `uv pip install -e plugins/phimm meeteval==0.4.3 scipy rapidfuzz` (`sacrebleu==1.5.1` +
   Qwen2-Audio `eval_audio` dir for `meeting_eval` text normalization). Missing deps raise
   `MissingDependencyError`; install, do not work around.
2. Check inputs cover the same units: same recordings/sessions and identical references across
   systems (`bootstrap`/`longform` refuse unpaired inputs).
3. Run the module, e.g. CI for an OpenLong comparison from stored counts:
   ```bash
   python -m recipe.phimm.analysis.bootstrap --corpora earnings21 earnings22 coraal \
     --run H2='az://.../H2/val_data_gen/{corpus}/1400.jsonl' --run E7='az://.../E7/val_data_gen/{corpus}/0.jsonl' \
     --baseline H2 --reps 2000 --seed 0 --out-csv data/bootstrap.csv --out-json data/bootstrap.json
   ```
   Long-form variants + E5: `python -m recipe.phimm.analysis.longform --run H2=... --overlap-run E3=...
   --baseline H2 --dedup H2 --bins H2 E1 --out data/analysis.json`.
   D/S/I: `python -m recipe.phimm.analysis.dsi --input E7='.../{corpus}/0.jsonl' --corpora ... --out-dir data/dsi`.
   Meetings: see `diar-eval`.
4. Check `rescoring_mismatches_vs_stored` / `matches_stored`: non-zero means the stored counts
   came from another scorer version (see below) - say which numbers you report.
5. Write results under `asr-exp-results/<line>/runs/<exp>-<date>/data/` and the table into the
   report (see `report-experiment`, research-line template). For the OpenASR workbook add
   `--bootstrap-csv data/bootstrap.csv` to `openasr-report`'s builder.

## Reporting rules (must)

- Every WER/DER comparison carries the paired-bootstrap 95% CI (`delta [lo, hi]` pp), the unit
  (recording/session), reps and seed; say "significant" only when the CI excludes 0.
- Quote the scorer: `scorer_provenance()` in the JSON output (verl commit + normalizer sha256).
  English numbers before `de22ea9a` (spelling map) and before `ab6d6ee9` (upstream
  open_asr_leaderboard normalizer) are **not comparable** with later ones; rescore old outputs
  offline (`tools/openlong_rescore.py`, or this toolkit on the saved JSONL) before mixing.
- Diarization: name collar / overlap setting, MeetEval version (0.4.3) and the English
  normalizer (`davidai_score --english-normalizer`, default `hf_english` = protocol B0 numbers).
- Positional (E5) bins use ordinary-word alignment: never add them to compound-aware WER tables.
- Keep raw text out of committed artifacts when the data is internal; commit integer counts.

## Regression evidence (all exact)

- `bootstrap` reproduces longform-asr round 4 (E8 vs E4/E7, 2,000 reps seed 0) and ctx-mseg-rl
  Single->Random (20,000 reps seed 394): `plugins/phimm/tests/test_analysis_bootstrap.py`.
- `diar.*` reproduce protocol B0 DavidAI seed 0 (DER c0.25 no-overlap 9.51, c0 all 36.55, RL WER
  11.05, WDER 0.96, cpWER 11.37, per-session frame terms): set `ASR_ANALYSIS_B0_DIR` and run
  `plugins/phimm/tests/test_analysis_diar.py::test_b0_davidai_regression`.
