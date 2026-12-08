# Tier 1 100k — RS23 + SNR −5 to +5 v1

Independent version of `../rs23_v1`; original YAML, JSONL and audio remain unchanged.
Eight published locales each retain 100,000 parent rows (800,000 total): ar-SA,
de-DE, en-IN, fr-FR, it-IT, ja-JP, ko-KR, zh-CN. The six pending locales are
recorded in `version.json`; this is a fixed snapshot.

Each locale has its own YAML. The loader maps `audio_chunk` into scalar
`audio_path`, then uses `random_split.count: [2, 3]`, `seed: 42`. Each parent stays one row
with a complete reference and ordered audio segments covering the utterance.
`post_process.audio_augment` applies `snr: [-5, 5]`, `seed: 0` independently to
these segments. The SNR setting is sampled uniformly and fixed during dataset
preparation; white-noise samples are fresh on each audio load. No other audio
effects are added.

`training_available.yaml` supplies the training mix and reward routing.
`validation_tier1_dtest.yaml` supplies all 14 Tier 1 locales: 73 distinct Dtest
datasets, 45 TER memberships and 44 EER memberships. Shared datasets are loaded
once; EER is enabled only for its designated datasets, using strict nondisfluency
Display reference scoring. Validation audio has no RS23 or SNR augmentation.
The canonical TER/EER suite lists are retained in `_inhouse_suites` for auditing;
standard training validation reports the per-dataset metrics.

Full experiment config:
`v2611_dev/ctx_display/remax_2611s3a_tier1_100k_rs23_snrn5p5.yaml`.
It follows the EN1k context Display recipe: generated text history H2, same
checkpoint, GSPO/ReMax optimizer and resources; batch 128 and prompt limit 4096.
One epoch uses 6,250 updates. This preparation does not launch training.

## 5K per locale variant

`training_5k.yaml` selects 5,000 shuffled parent rows from each of the eight
published locales: 40,000 samples total. It reuses the same JSONL and RS23/SNR
transforms. Full experiment:
`v2611_dev/ctx_display/remax_2611s3a_tier1_5k_rs23_snrn5p5.yaml`.
With batch 128, one epoch has 312 full updates and drops 64 leftover rows.
Tier 1 validation remains complete. See `sampling_5k.json` for counts.

## Compact datasource names

Training uses `tr_ar_sa`, `tr_en_in`, etc. Validation uses `val_en_us_conv`,
`val_en_us_meet`, `val_en_us_bank`, etc. `val_ar_sa_conv_msa` distinguishes the
MSA conversation set; `val_ar_sa_dict_ar_bh` preserves the report/data-locale
distinction. All 81 names are unique. Full original names are mapped in
`datasource_names.json`.

`tier1_dtest_compact.yaml` retains the canonical validation audio, references and
prompts with compact datasource names and minimal runtime metadata. Mix budgets, reward routing and `_inhouse_suites`
use the same compact names. The shared canonical Dtest config is unchanged.

## Minimal runtime metadata

Training adds no custom `extra_keys`: the loader keeps its standard `id`,
`language` and `keywords`. Validation additionally keeps `parent_audio_path`
for recording grouping. TER/EER use the unchanged Display ground truth and
explicit scorer locale; original JSONL and manifests retain source provenance.
`audio_path` remains a top-level loader field. Redundant validation `prompt`
and `language` overrides are removed: `add_task_info` generates the same
Display prompt and language for all 73 datasets.

## 25K per locale meetings variant

`training_25k.yaml` selects 25,000 parent rows per published locale: 200,000
training rows total across eight locales. It reuses the same JSONL, RS23 and
SNR transforms. The experiment is
`v2611_dev/ctx_display/remax_2611s3a_tier1_25k_rs23_snrn5p5_meetings.yaml`.
With batch 128, one epoch uses 1,562 updates and drops 64 leftover rows.
Validation uses the 14-locale meetings TER/EER mix (16 datasets).
See `sampling_25k.json` for sampling counts.
