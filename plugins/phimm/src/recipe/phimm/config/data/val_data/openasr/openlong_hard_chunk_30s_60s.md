# OpenLong hard 30-second and 60-second validation

These versions cut the same 440 complete recordings from time zero on the sample
grid. Cuts do not overlap and the shorter final chunk is retained. They reuse
existing ZIP audio members; full-parent transcripts and verbatim English
language-hint prompts match the 2s/4s/8s versions exactly. Existing segmentation
boundaries and reference histories are discarded. Recognition is joined for
full-parent scoring.

| Corpus | Parents | 30s chunks | 60s chunks |
| --- | ---: | ---: | ---: |
| Earnings21 | 44 | 4,731 | 2,376 |
| Earnings22 | 125 | 14,452 | 7,260 |
| CORAAL | 271 | 19,449 | 9,794 |
| Total | 440 | 38,632 | 19,430 |

Eval presets: `eval_openlong_hard_chunk_30s_zip` and
`eval_openlong_hard_chunk_60s_zip`, under `v2611_dev/eval`.
The paired data configs are `openlong_hard_chunk_{30s,60s}_verb_langhint_zip.yaml`.
Publication roots:

```
az://orngwus2cresco/data/boren/data/Evaluation/OpenLong_hard_chunk_30s_v1
az://orngwus2cresco/data/boren/data/Evaluation/OpenLong_hard_chunk_60s_v1
```

Each root includes three compressed parent manifests, `preparation.json`,
`val_data.yaml`, and `validation_verified.json`. Preparation records original
parent identities, reference hashes, exact duration and chunk counts, and manifest
SHA256. Uploaded bytes were read back, and the production ASRDataset and
expand_segments verified all parents and chunks. ZIP waveform loading is checked
on every participating evaluation node before submission.

Reproduce with `recipe.phimm.tools.openlong_hard_chunk --chunk-seconds 30`
(or `60`), `--input-root` pointing to the verified hard2s release,
`--output-dir` a fresh directory, and `--publish-root` the corresponding URI.
This rebuilds cuts from each original full duration and does not merge old cuts.

Current comparison: original 2611s3a without context, and Split Final2082 with
chain_size 1, 2, -1. Model, greedy decoding and other settings match 2s/4s/8s.
All five durations are separate evaluations; historical segmentation-aware
30-second results are not used as hard30s results.
