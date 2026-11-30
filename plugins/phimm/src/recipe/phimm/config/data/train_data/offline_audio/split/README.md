# Split training manifests on Orange

| Source | Original (`org`) rows | Segmented (`sc23`) rows |
| --- | ---: | ---: |
| Earnings, excluding FL | 24,868 | 22,481 |
| FL | 2,712 | 1,928 |
| Fisher | 266,555 | 266,555 |

Each individual YAML contains one dataset. `train_org.yaml` contains Earnings original and Fisher original; `train_sc23.yaml` contains Earnings segmented and Fisher segmented. FL is separate in `fl_org_sc23.yaml`, containing both `fl_org` and `fl_sc23`. All paths refer to uncompressed JSONL on Orange, published through `orngtransfer`. `publication.json` records exact URIs, counts, sizes and SHA256 verified by downloading every final Orange file.

Data sources are `earnings_org`, `fl_org`, `fisher_org`, `earnings_sc23`, `fl_sc23`, and `fisher_sc23`. A training recipe must use these names in mixing and reward routing. These files set no sampling quotas or training parameters.

`fl_org_sc23_target_only.yaml` is a variant of `fl_org_sc23.yaml` with `add_task_info.target_only: true` for both FL entries. It instructs English-only transcription; JSONL paths, references, and data source names stay the same. `fl_org_sc23.yaml` explicitly disables target-only; the other dataset lists leave it unset.

Original means the complete existing training clip, not an entire recording. Segmented uses the saved 2–3 chunks with the complete original transcript. FL includes the existing FL_only/TypeA/TypeB/TypeC examples, including empty references. All source metadata and transcripts are retained. The source audio already resides on Orange and is referenced, not duplicated. Some Earnings and FL originals have no eligible segmented counterpart.

The completed Split experiment used a mixed original+segmented Earnings/FL pool and segmented Fisher. These separated dataset lists are new inputs; they do not alter the historical experiment configuration.
