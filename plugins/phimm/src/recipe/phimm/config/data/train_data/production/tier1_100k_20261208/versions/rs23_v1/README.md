# Tier 1 100k — RS23 v1

Independent snapshot of the eight currently published locales: ar-SA, de-DE,
en-IN, fr-FR, it-IT, ja-JP, ko-KR, zh-CN. Each retains 100,000 parent utterances
(800,000 training rows total). The original JSONL and audio are reused. The parent JSONL and YAML digests
are recorded in `version.json`; earlier YAML digests remain in the compaction audit.

Each locale has an independent `<locale>.yaml`. `tier1_available_100k.yaml`
combines these eight configs. Apply `training_available.yaml` after an experiment
base to set the matching data sources, sample counts, reward mapping and
`data.max_audio_dur=null`.

```yaml
defaults:
  # Your experiment base goes first.
  - /data/train_data/production/tier1_100k_20261208/versions/rs23_v1/training_available
  - _self_
```

The existing `pre_process.random_split` uses `count: [2, 3]`, `seed: 42`.
It chooses the segment count uniformly per row and samples random percentage
boundaries. The row index and seed determine the result. Segments remain ordered
and cover the original utterance; the full transcript and one training row per
parent are retained. This splits audio within an utterance, not train/validation
data. No noisy/hard augmentation is added.

The loader first maps scalar `audio_chunk` into `audio_path`, as required by
`random_split`. Runtime metadata uses only the loader defaults: `id`, `language`
and `keywords`. Source references remain in audio specifications; locale and
annotation provenance remain in the original JSONL and sampling manifests.

This version is a fixed snapshot. The six remaining locales (en-GB, en-US,
es-ES, es-MX, hi-IN, pt-BR) are still pending publication and are not included.
Later base-directory publication does not silently expand this version.
