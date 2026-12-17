# Pinned Open ASR Leaderboard normalizers

Last updated: 12/16/2026

`normalizer.py` and `english_abbreviations.py` are verbatim copies from [huggingface/open_asr_leaderboard@50e55c29b5](https://github.com/huggingface/open_asr_leaderboard/tree/50e55c29b5/normalizer), apart from the source-commit header. Keep them separate from the legacy normalizers: those are shared with training rewards and non-English evaluation.

## Runtime scoring

`ASRAgentLoop.run` and `sft.full_eval_audit.rescore` dispatch through the same reward map and registry, with no dataset-specific scorer override. `val_openasr_en` (and URGENT's `val_urgent_en`) selects `openasr_en_eval`, which extracts hypothesis text with the existing `get_hyp_text` and calls `measure_openasr_en_wer`: upstream `EnglishTextNormalizer` independently on both sides, followed by `kaldialign.edit_distance(..., merge_compounds=True)`. This is the single English WER scorer for both OpenEN short-form and OpenLong. The shared `v2611_dev/base.yaml` already maps earnings21, earnings22, coraal and the short-form English sources to `val_openasr_en`; experiment overrides agree, so no config duplication is needed. The denominator is the normalized reference length, without the legacy compound-pair rewrite or a per-record minimum of one word. Like upstream `prepare_data` in `normalizer/data_utils.py`, normalized-empty references and the `ignore time segment in scoring` marker are excluded: their WER error/reference counts are zero, regardless of hypothesis. Existing WER/count and keyword-count output fields are preserved; keyword scoring itself is unchanged.

`aggregate_error_rates` sums error/reference counts within each corpus and CORAAL subset. The default `val-core/coraal/p_err/mean@1` remains pooled. Additional metrics are `val-core/coraal/macro_p_err/mean@1`, the unweighted mean of ATL, DCA, DCB, DTA, LES, PRV, ROC and VLD, and per-subset WER under `val-aux/coraal_<subset>/p_err/mean@1`. Subsets are parsed solely from `extra_info.id` (`coraal_<subset>_...`). Incomplete or unknown coverage logs a warning and omits the macro metric. Baselines with `metric: p_err` compare pooled values; a macro baseline must explicitly select `metric: macro_p_err` (ordinary corpora use their corpus WER). Missing macro coverage never falls back to pooled. Runtime values are fractions, and intermediate means are not rounded. `val-core/openlong/macro_p_err/mean@1` is the equal mean of Earnings21 WER, Earnings22 WER and CORAAL macro WER, emitted only when all three are available. The offline rescoring command reads this aggregate result and additionally prints a comparison using pooled CORAAL under `three_corpus_mean_percent`. OpenLong pooled WER and redundant pooled diagnostics are not emitted as validation metrics.

Aliases such as `earnings21_u2`, `earnings22_u2`, `coraal_u2` and `coraal_atl` use the same English scorer. Only explicit reward-map/registry entries are accepted; unmapped sources raise `ValueError` in training and evaluation. Their metrics stay under their own source names and are deliberately not folded into the canonical three-source OpenLong mean: U2/region-only evaluations have different coverage and may coexist with the full corpora, so silently merging them could double-count recordings or publish an incomplete suite.

The independent SFT full-evaluation audit retains its pooled corpus-count proof and compares CORAAL against `val-core/coraal/p_err/mean@1`. Audit records include `logged_metric_key` to distinguish that comparison, and scoring snapshots include the nested upstream normalizer files.

## Reward isolation

`asr_vote.compute_score` uses `asr_measure` and `asr_metrics.measure`/`normalize_text`, then `tn.TN_DICT` (including the original `openasr_en` normalizer) and SequenceMatcher. It does not call `normalize_for_wer` or `measure_wer`. `asr_response` only parses and cleans responses. The legacy multilingual `openasr_eval` still calls `measure_wer` -> `normalize_for_wer`; it, Hindi OIWER and all original normalizer files remain unchanged. The English WER scorer changes from `_HFEnglishTextNormalizer` to the pinned upstream normalizer; its only registry entries are `val_openasr_en` and `val_urgent_en`. Training sources retain their `train_*` registrations and sampled/greedy rewards retain the original normalizers.

## Reproduce saved results (read-only)

From `plugins/phimm`, with the usual ASR dependencies and `kaldialign==0.12.0` installed:

```bash
PYTHONPATH=src python -m recipe.phimm.tools.openlong_rescore /home/boren/.cache/e22work/runs v4 v2acont v2a --workers 8
PYTHONPATH=src pytest tests/test_asr_metrics.py tests/test_english_eval_scoring.py tests/test_segment_reward.py
```

The rescoring command uses `score_response` with the shared v2611_dev reward map and registry, including response parsing and keyword scoring. It reads `output`, `gts`, and `asr_detail.extra_info.id` without altering inputs and prints explicitly named percentage-valued metrics. It does not reuse stored legacy counts.

## Multilingual leaderboard scoring (`val_openasr_ml_lb`)

`chinese_normalizer.py`, `armenian_normalizer.py`, `urdu_normalizer.py` and `multilingual.py` are copied from [huggingface/open_asr_leaderboard@7696cace21](https://github.com/huggingface/open_asr_leaderboard/tree/7696cace212dd1f0ae15122b43016a3df4370794/normalizer). `normalizer.py` is unchanged between 50e55c29b5 and 7696cace21, so it is shared. `multilingual.py` holds `MultilingualNormalizer`/`ml_normalizer` from `data_utils.py` and `CER_LANGUAGES`, `split_characters`, `normalize_compound_pairs` and the per-pair body of `_align_pair` (multilingual) from `eval_utils.py`, verbatim apart from imports.

`reward/openasr_ml_lb.py` keeps each dataset's legacy fields (`n_err`/`n_ref` from `openasr_eval`, or the MOE 18143a6e expansion scorer for the zh/vi rows) and adds `lb_n_*` counts: `ml_normalizer(text, lang=...)` on both sides (keep-marks symbol removal, `regex` punctuation removal, per-language dispatch: zh Chinese, hy Armenian, ur Urdu, vi number/tone rules), then CER over graphemes for zh, otherwise `normalize_compound_pairs` and `kaldialign.edit_distance(..., merge_compounds=True)`. There is no Portuguese modernization and no per-utterance minimum reference length; raw references that are empty or `ignore time segment in scoring` are dropped as in `run_eval_ml.py`. `aggregate_error_rates` pools them per corpus into `val-core/<source>/lb_p_err/mean@1`. Hindi (`val_openasr_hi_in`) mirrors its voi_oiwer counts into `lb_n_*`. Armenian and Urdu have no legacy scorer, so their legacy fields equal the leaderboard counts.

The leaderboard averages each language over its datasets (e.g. fr = mean of FLEURS, MCV, MLS WER); zh (CER), hi and ur are reported on their own. `tests/test_openasr_ml_lb.py` checks sampled pairs against a checkout of the leaderboard at that commit when `OPEN_ASR_LEADERBOARD_DIR` is set.
