# Pinned English evaluation normalizer

Last updated: 12/11/2026

`normalizer.py` and `english_abbreviations.py` are verbatim copies from [huggingface/open_asr_leaderboard@50e55c29b5](https://github.com/huggingface/open_asr_leaderboard/tree/50e55c29b5/normalizer), apart from the source-commit header. Keep them separate from the legacy normalizers: those are shared with training rewards and non-English evaluation.

## Runtime scoring

`ASRAgentLoop.run` and `sft.full_eval_audit.rescore` dispatch through the same reward map and registry, with no dataset-specific scorer override. `val_openasr_en` (and URGENT's `val_urgent_en`) selects `openasr_en_eval`, which extracts hypothesis text with the existing `get_hyp_text` and calls `measure_openasr_en_wer`: upstream `EnglishTextNormalizer` independently on both sides, followed by `kaldialign.edit_distance(..., merge_compounds=True)`. This is the single English WER scorer for both OpenEN short-form and OpenLong. The shared `v2611_dev/base.yaml` already maps earnings21, earnings22, coraal and the short-form English sources to `val_openasr_en`; experiment overrides agree, so no config duplication is needed. The denominator is the normalized reference length, without the legacy compound-pair rewrite or a per-record minimum of one word. Like upstream `prepare_data` in `normalizer/data_utils.py`, normalized-empty references and the `ignore time segment in scoring` marker are excluded: their WER error/reference counts are zero, regardless of hypothesis. Existing WER/count and keyword-count output fields are preserved; keyword scoring itself is unchanged.

`aggregate_error_rates` sums error/reference counts within each corpus and CORAAL subset. `val-core/coraal/p_err/mean@1` is the unweighted mean of ATL, DCA, DCB, DTA, LES, PRV, ROC, and VLD, and `val-core/openlong/p_err/mean@1` is the unweighted mean of Earnings21, Earnings22, and that CORAAL mean. Subsets are read from explicit `extra_info.subset`, `coraal_<SUBSET>_...` IDs, or `coraal/<SUBSET>/...` parent/segment audio paths (including ZIP-backed lists). Missing, unknown or incomplete subset coverage logs a warning and omits the canonical macro metrics without interrupting validation; explicitly named pooled diagnostics remain available. Per-subset rates are under `val-aux/coraal_<subset>/p_err/mean@1`. The old aggregation (with new upstream per-record scoring) remains under `val-aux/coraal/pooled_p_err/mean@1` and `val-aux/openlong/pooled_coraal_p_err/mean@1`. Runtime metrics are fractions, not percentages; intermediate means are not rounded. Historical `val-core/coraal/p_err/mean@1` was pooled and must not be directly compared with the new macro metric.

Aliases such as `earnings21_u2`, `earnings22_u2`, `coraal_u2` and `coraal_atl` use the same English scorer. Explicit reward-map/registry entries always win, preserving training overrides. Unregistered variants fall back to the longest configured English-evaluation source prefix after case-folding and replacing hyphens with underscores; no additional alias list is maintained. Their metrics stay under their own source names and are deliberately not folded into the canonical three-source OpenLong mean: U2/region-only evaluations have different coverage and may coexist with the full corpora, so silently merging them could double-count recordings or publish an incomplete suite.

The independent SFT full-evaluation audit retains its pooled corpus-count proof and compares CORAAL against the explicitly named pooled diagnostic, not the canonical macro metric. Audit records include `logged_metric_key` to distinguish that comparison, and scoring snapshots include the nested upstream normalizer files.

## Reward isolation

`asr_vote.compute_score` uses `asr_measure` and `asr_metrics.measure`/`normalize_text`, then `tn.TN_DICT` (including the original `openasr_en` normalizer) and SequenceMatcher. It does not call `normalize_for_wer` or `measure_wer`. `asr_response` only parses and cleans responses. The legacy multilingual `openasr_eval` still calls `measure_wer` -> `normalize_for_wer`; it, Hindi OIWER and all original normalizer files remain unchanged. The English WER scorer changes from `_HFEnglishTextNormalizer` to the pinned upstream normalizer; its only registry entries are `val_openasr_en` and `val_urgent_en`. Training sources retain their `train_*` registrations and sampled/greedy rewards retain the original normalizers.

## Reproduce saved results (read-only)

From `plugins/phimm`, with the usual ASR dependencies and `kaldialign==0.12.0` installed:

```bash
PYTHONPATH=src python -m recipe.phimm.tools.openlong_rescore /home/boren/.cache/e22work/runs v4 v2acont v2a --workers 8
PYTHONPATH=src pytest tests/test_asr_metrics.py tests/test_english_eval_scoring.py tests/test_segment_reward.py
```

The rescoring command reads `output`, `gts`, and `asr_detail.extra_info.id` without altering inputs and prints explicitly named percentage-valued metrics. It does not reuse stored legacy counts.
