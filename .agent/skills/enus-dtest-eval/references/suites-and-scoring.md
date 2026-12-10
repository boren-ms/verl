# Suite and scoring contract

Canonical paths relative to the verl repository:

- Data: `plugins/phimm/src/recipe/phimm/config/data/val_data/inhouse/enus_dtest.yaml`
- Eval: `plugins/phimm/src/recipe/phimm/config/v2611_dev/eval/eval_enus_dtest.yaml`
- Loader: `plugins/phimm/src/recipe/phimm/data/inhouse_dtest_enus.py`
- Scorer: `plugins/phimm/src/recipe/phimm/reward/asr_inhouse_measure.py`
- Parser: `plugins/phimm/src/recipe/phimm/reward/asr_response.py`

Inspect current files. Defaults are not evidence of effective runtime values.
The eval config defaults to two nodes, while past standalone runs explicitly
used one node: compose topology explicitly.

| Key | Dataset | Parents | Segments | Official suites |
| --- | --- | ---: | ---: | --- |
| conversation | Conversation DTEST FY21Q1 | 32 | 731 | TER |
| meetings | Conversation OnlineMeetings DTEST FY25Q3 OfflineDataCollection | 10 | 740 | TER, EER |
| product | OnlineMeetings CS Product FY22 FullMeeting | 5 | 596 | TER, EER |
| shiproom | OnlineMeetings CS Shiproom FY22 | 5 | 734 | TER, EER |
| dictation | Dictation Commonset OfficeOffline FY24Q3 OfflineDataCollection | 113 | 774 | TER |
| banking | CustomerSpeechDomainSet DTEST Banking Entity FY23Q4 | 36 | 626 | EER |
| medical | CustomerSpeechDomainSet DTEST Medical Entity FY23Q4 | 69 | 1193 | EER |

- **TER5:** conversation, meetings, product, shiproom, dictation; 165 parents,
  3575 segments.
- **EER5:** banking, medical, meetings, product, shiproom; 125 parents,
  3889 segments, 8584 reference entities.
- **Union7:** 270 parents, 5394 existing segments. Decode shared datasets once.
  Banking/Medical TER is supplementary and excluded from TER5.
  Conversation/Dictation have no annotated EER.

These are established manifest versions. For user-selected different versions,
record the changed scope and counts. The bundled helper supports this version.

## Fixed metric semantics

- TER: native **disfluencytolerant TER 2.22.1**, error/ref counts summed within
  each dataset. Verify the scorer caches backends with `threading.local()`;
  sharing mutable TER instances across `asyncio.to_thread` calls previously
  corrupted counts.
- EER: **SpeechInsight 2.28.4**, `strict_eer=true`,
  `eer_mode=nondisfluency`, `eer_reference=display`, against entity-annotated
  **DisplayTranscription** references. Preserve annotations, not just text.
- Preserve English hint, audio and original parent/segment boundaries.
  **Verb changes the prompt only**; keep DisplayTranscription references and
  metric recipes for Display-versus-Verb comparisons. Legacy verbatim-reference
  metrics are a different comparison.
- Route conversation/dictation to TER only; the five EER datasets to TER plus
  strict EER. Use the config's in-house reward map.
- Replay `detail['segment_outputs']` directly into `eval_score(...)` once.
  `asr_detail` may be a JSON string; metadata may be under `extra_info` or
  `parent_info`. Inspect actual rows. Never preparse text and parse it again.
- Confirm CPU/native **per-parent** error and reference counts exactly match
  for fixed native scores. For old buggy scores, preserve old counts and
  publish corrected CPU counts with explicit provenance; matching known wrong
  counts is not a gate. TER reference denominators can depend on disfluency
  alignment: match original references, not an assumed universal denominator.

## Aggregation

Use fractions internally. Dataset rate = `sum(errors)/sum(references)`.
Official mean = `sum(five dataset rates)/5`, using unrounded rates. Do not
average parent rates, pool counts for the primary mean, average rounded
percentages, or mix the suites.

Dataset reduction = `1 - target_rate/baseline_rate`.
Suite reduction = `1 - target_equal_mean/baseline_equal_mean`, **not the mean
of dataset reductions**. A zero baseline yields undefined RR (`N/A`), not zero.
Positive is better. Label TER RR / EER RR; if requested as “WERR”, explain
that these are relative reductions of the indicated TER/EER metric.
