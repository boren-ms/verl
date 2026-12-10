# Production Tier 1 training subsets

Published and loader-verified: **8 locales, 800,000 utterances**.
Target: 14 locales, 100,000 per locale (1,400,000 total).
Pending locales: en-GB, en-US, es-ES, es-MX, hi-IN, pt-BR.

`sampling.json` records actual counts, source kinds, SHA256, quality filters and Orange JSONL paths.
Each `<locale>.yaml` loads that locale's sampled JSONL. `tier1_available_100k.yaml` combines the verified locales.
The compressed JSONL data lives on Orange at `az://orngwus2cresco/data/boren/data/verl/tier1_training_100k_20261208/jsonl/`; it is not checked into Git.

Apply `/data/train_data/production/tier1_100k_20261208/training_available@_global_`
after an experiment base to set the training data, equal 100,000-row sampling, expected row count,
full audio duration and default training reward mapping. Model, resources and validation come from that base.

Sampling is deterministic, without replacement, by source priority and then chunk/record SHA256 ranks
(seed `tier1-100k-20261208`). It is chunk-first rather than uniform across all candidate utterances.
HumanCaption requires exact locale, human score >= 3.5 and 0 <= WER <= 0.30.
Source type and HC scores are quality proxies; no listening audit was performed.

All training YAMLs, including earlier versions, use only the loader default
`extra_info` fields (`id`, `language`, `keywords`). Original JSONL retains
annotation provenance. `metadata_compaction.json` records changed YAML digests.

`validation_meetings/validation.yaml` supplies the meetings-only Tier 1 Dtest
TER/EER mix, with a separate YAML per locale and compact runtime metadata.
