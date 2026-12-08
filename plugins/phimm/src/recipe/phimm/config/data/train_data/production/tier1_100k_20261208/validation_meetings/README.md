# Tier 1 meetings validation

All existing Tier 1 OnlineMeetings validation data: 14 locales and 16 distinct
source datasets. EN-US includes OnlineMeetings, Product and Shiproom; every
other locale has its OnlineMeetings dataset. All source rows are retained.
Existing Orange JSONL and audio are reused without copying or augmentation.

Each `<locale>.yaml` is independently loadable. `tier1_dtest_meetings.yaml`
combines all sources. Include `validation.yaml@_global_` after an experiment
base to install the matching TER/EER reward routing. Both suites contain all
16 datasets; EER uses the existing strict nondisfluency Display-reference scorer.

Prompts and language come from `add_task_info`. The formatter retains its default
`id`, `language`, `keywords`, plus `parent_audio_path` for recording grouping.
`sampling.json` records source paths and verified recording/segment counts.

The current 25K-per-training-locale experiment (200,000 training rows) is
`v2611_dev/ctx_display/remax_2611s3a_tier1_25k_rs23_snrn5p5_meetings.yaml`.
The earlier 5K-per-locale experiment remains available.

Verified totals: **671 parent recordings and 11,763 audio segments**.
Per-locale counts are in `sample_distribution.csv` and `sampling.json`. All
source JSONL rows were checked; the real loader formatted three rows per source.
