# en-US DTEST: TER and EER suites

`enus_dtest.yaml` contains the union of the two suites, with seven unique datasets.
Meetings, Product, and Shiproom are shared and are decoded once. The existing
normalized manifests, original segment boundaries, full-recording references,
display task, and English language hint are preserved.

| Data source | TER suite | EER suite | Metrics in the combined preset |
|---|---|---|---|
| conversation | Yes | No | TER |
| meetings | Yes | Yes | TER and EER |
| product | Yes | Yes | TER and EER |
| shiproom | Yes | Yes | TER and EER |
| dictation | Yes | No | TER |
| banking | No | Yes | TER and EER |
| medical | No | Yes | TER and EER |

The union contains 270 recordings and 5,394 existing segments. Conversation and
Dictation have no entity evaluation annotations; their EER is unavailable, rather
than zero. Shared datasets use their existing TER manifest URI; these match the
audited references and segment boundaries of the corresponding EER manifests.

The combined standalone preset is `v2611_dev/eval/eval_enus_dtest.yaml`. It uses
our Step40 v2 (`40_merged`) checkpoint by default; override the model path to
evaluate another checkpoint. It routes both metric types through the fixed
production `asr_inhouse_measure.eval_score` implementation:

- TER: disfluency-tolerant TER 2.22.1, en-US, full DisplayTranscription reference.
- EER: SpeechInsight 2.28.4, nondisfluency, DisplayTranscription, strict scoring.

`eval_score` returns TER counts/rate and `score = 1 - TER`; the entity route
also returns EER counts/rate. EER is a separate reported metric, not a term added
to the scalar TER reward.

Report each official suite's average as the equal mean of its five dataset
rates: TER over Conversation/Meetings/Product/Shiproom/Dictation; EER over
Banking/Medical/Meetings/Product/Shiproom. TER is additionally available on
Banking/Medical, but a seven-dataset TER mean must be labeled separately.

Compose without submitting a job:

```bash
python -m recipe.phimm.main_asr_eval \
  --config-path config/v2611_dev/eval --config-name eval_enus_dtest --cfg job --resolve
```

For actual submission use `plugins/phimm/submit.py --evaluate` with a unique
submission ID, audit capacity first, and explicitly set
`trainer.nnodes` and `trainer.n_gpus_per_node` to match that capacity.
`eval_enus_ter` still selects exactly its five original datasets and only TER;
`eval_enus_ter_missing` selects only Conversation and Dictation. The existing
`eval_enus_eer` preset still selects its original five EER datasets. Changing the
combined preset does not expand already prepared TER-only supplement jobs.
