# Split training manifests on Orange

| Source | Original (`org`) rows | Segmented (`sc23`) rows |
| --- | ---: | ---: |
| Earnings, excluding FL | 24,868 | 22,481 |
| FL | 2,712 | 1,928 |
| Fisher | 266,555 | 266,555 |

Each individual YAML contains one dataset. `train_org.yaml` contains Earnings original and Fisher original; `train_sc23.yaml` contains Earnings segmented and Fisher segmented. FL is separate in `fl_org_sc23.yaml`, containing both `fl_org` and `fl_sc23`. All paths refer to uncompressed JSONL on Orange, published through `orngtransfer`. `publication.json` records exact URIs, counts, sizes and SHA256 verified by downloading every final Orange file.

Data sources are `earnings_org`, `fl_org`, `fisher_org`, `earnings_sc23`, `fl_sc23`, and `fisher_sc23`. A training recipe must use these names in mixing and reward routing. These files set no sampling quotas or training parameters.

`fisher_sc23_sr44100.yaml` adds `post_process.audio_augment.aresample: 44100` to
`fisher_sc23.yaml`. Each selected audio segment is resampled to 44.1 kHz before
the loader's later normalization to the model's 16 kHz input rate. It uses the
same manifest, data source, prompts and metadata fields as `fisher_sc23.yaml`.

`fisher_sc23_sr44100_snrn5p10.yaml` additionally sets `snr: [-5, 10]`.
The tag `snrn5p10` denotes -5 to +10 dB, sampled uniformly per utterance load;
FFmpeg adds white noise after resampling.

`fl_org_sc23_target_only.yaml` is a variant of `fl_org_sc23.yaml` with `add_task_info.target_only: true` for both FL entries. It instructs English-only transcription; JSONL paths, references, and data source names stay the same. `fl_org_sc23.yaml` explicitly disables target-only; the other dataset lists leave it unset.

Original means the complete existing training clip, not an entire recording. Segmented uses the saved 2–3 chunks with the complete original transcript. FL includes the existing FL_only/TypeA/TypeB/TypeC examples, including empty references. All source metadata and transcripts are retained. The source audio already resides on Orange and is referenced, not duplicated. Some Earnings and FL originals have no eligible segmented counterpart.

The completed Split experiment used a mixed original+segmented Earnings/FL pool and segmented Fisher. These separated dataset lists are new inputs; they do not alter the historical experiment configuration.

`ml1k_sc23.yaml` contains 11,000 samples (1,000 each for en, de,
es, fr, it, nl, pl, pt, ja, ko and zh), derived from the original
`foreign_language_1k_09e24427354c1064/train_1k.jsonl` manifest. It uses
`ml1k_sc23` as its data source. Each sample has two or three fixed,
ordered percentage selectors in `audio_path`, covering its entire source audio
without gaps or overlaps. The existing `random_segment` transform uses seed 42
and a minimum segment fraction of 0.1. There are 5,510 two-segment samples and
5,490 three-segment samples, totaling 27,490 segments. The complete original
transcript remains the parent reference; segment-level transcripts are not
invented. Language hints follow each row's language, with no English override
or foreign-language masking. Source metadata is retained. The source manifest
does not provide audio durations, so this YAML does not request `audio_length`.
`multilingual_1k_sc23.preparation.json` records counts, settings, hashes and
Orange publication verification separately from the Earnings/FL/Fisher audit.

`fisher_numbers_v1.yaml` lists the Fisher rows whose reference contains a number
(61,615 of 266,555 rows in each of `fisher_org` and `fisher_sc23`), with data
sources `fisher_numbers_org` and `fisher_numbers_sc23`. Rows keep every source
field and `text` unchanged, adding `number_spans`, `text_written` (numbers
rewritten as digits, verified with the upstream English normalizer) and
`text_written_status`. `plugins/phimm/scripts/build_fisher_numbers.py` builds it;
`summary.json` and `membership.jsonl` (1-based source line numbers) are in
`az://orngwus2cresco/data/boren/data/Training/fisher_numbers_v1/`. No recipe uses
it yet.

`fisher_numbers_written_v1.yaml` reads the same manifests and data sources but
maps `text_written` to `text` in `pre_process` (so both `ground_truth` and
`gt_output` are written style) and adds the Fisher SNR [-5, +5] dB augmentation
of `fisher_{org,sc23}_snrn5p5.yaml` (seeds 43/45). It keeps all three
`text_written_status` values; no recipe uses it.

`fisher_numbers_written_changed_v1.yaml` is the same view restricted to
`text_written_status == changed` rows (51,910 of 61,615 per source). DataSpec
cannot filter rows, so the filtered manifests were published as plain data
preparation to `az://orngwus2cresco/data/boren/data/Training/fisher_numbers_v1_changed/`
(`fisher_org_numbers_changed.jsonl` sha256 `c610b4d1...cb2e7555`,
`fisher_sc23_numbers_changed.jsonl` sha256 `42d8f1c9...4e372e0085`; full hashes,
source hashes and row counts in that folder's `summary.json`). Used by
`v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_ft_fisher_numbers_written.yaml`.
