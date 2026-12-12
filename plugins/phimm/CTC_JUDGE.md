# L2 acoustic consistency reward

This opt-in experiment derives from `remax_2611s3a_sc23_v0d.yaml`. It keeps V0D data, sampling, optimization, context, topology (2×8 GPUs), checkpoint cadence and official scoring unchanged. It stops at 600 optimizer steps and validates every 200 steps. `asr.expected_training_steps` is used only by assertions in `preflight.py` and `agentic/trainer.py`, so it follows `${trainer.total_training_steps}`. The inherited learning rate is constant with zero warmup.

Each training node owns one frozen fp16 `facebook/wav2vec2-large-960h-lv60-self` Ray actor, explicitly sharing that node's GPU0 without reserving another GPU. CPU agent workers route to their local node's actor. The actor caches frame log probabilities for all segments of a parent until greedy and all sampled trajectories settle, including failure cleanup. Each segment receives one acoustic forward. Its score is `max(-summed_CTC_loss / max(target_tokens, 5), -50)`; length normalization precedes the floor and was already part of the original score. Parent scores average bounded segment scores with audio-duration weights. Targets requiring more frames than available (target tokens plus adjacent repeats) receive the same -50 floor. Non-finite logits/log probabilities or a non-finite loss for a feasible alignment remain errors; `zero_infinity` is never enabled.

Both sampled raw reward and greedy raw baseline receive `mu * kappa * S_ctc`. The existing ReMax advantage computation subtracts the greedy baseline once. Logs retain `wer_reward`, `ctc_score`, `ctc_reward`, their `greedy_*` values and the two component deltas. Official validation bypasses the judge; AISHELL bypasses it completely. Setting `mu=0` preserves the scorer result and does not create judge actors. Financial number conversion is isolated from official scoring normalization.

## Calibration and launch

Install the optional `plugins/phimm[ctcjudge]` extra into the existing environment with `uv`, without replacing GPU runtime packages. Materialize the pinned judge assets from the configured Blob directory on both nodes as needed. Its original Hugging Face revision is `54074b1c16f4de6a5ad59affb4caa8f2ea03a119`.

Use the standard submitter with `--config-path config/v2611_dev/earnings/prompt_ctx --config-name remax_2611s3a_sc23_v0d_ctcjudge`. First run with a unique calibration experiment name and these overrides:

```text
asr.ctc_judge.calibration_only=true
trainer.resume_mode=disable
```

This consumes one training batch at step 0 with fresh base weights, generates greedy and sampled trajectories, writes `ctc_calibration.json` and `ctc_calibration_rows.jsonl` under the local experiment root, and returns without any optimizer update. Each English sampled trajectory contributes once, regardless of segment count. AISHELL contributes no rows. Before rollout, the English parent UIDs and eight samples per parent must imply exactly the configured 992 expected trajectories. The resulting records must match every expected session; an incomplete rollout cannot silently produce a scale.

All 992 trajectories remain in the row artifacts. For scale estimation only, exclude a pair if any segment in its sample **or greedy** trajectory was floored, even when its duration-weighted parent score exceeds -50. Apply the same exclusion mask to both WER and acoustic deltas. The fixed scale is the population standard deviation of the remaining sampled-minus-greedy WER rewards divided by the population standard deviation of their acoustic deltas. This implementation chooses exclusion followed by ordinary population std, not MAD for the scale itself.

The summary reports sample clipping counts/fractions over 992 trajectories, greedy clipping counts/fractions over 124 unique parents, score quantiles for each side, and std plus `1.4826 * MAD` for both deltas before and after exclusions. If either side's clipping fraction exceeds 1%, calibration is rejected with a null kappa and no training. Zero variance or non-finite inputs also reject calibration. Row artifacts and a rejection summary persist for inspection. Logs retain `ctc_clipped`, `ctc_clipped_segments`, `ctc_impossible_segments` and their greedy counterparts.

Review the calibration artifacts, persist them durably, and write the resulting numeric `kappa` into the experiment config before production. A normal launch fails closed if `kappa` is absent, non-positive or non-finite. Calibration mode's temporary unit scale never trains and never replaces the fixed production value.

Before proceeding with the 600-step run, measure GPU0's complete device memory peak (including policy and judge) and judge/step wall times under co-residence. Stop and report if there is an OOM risk or the step time exceeds the matched V0D step time by more than 15%. Keep all development, smoke, training and evaluation resource use within the approved approximately 260 GPU-hour envelope. Do not launch C1, L2b, or extend training to 1074 steps under this request.

## Benchmark and decision

`scripts/benchmark_ctcjudge.py` measures isolated in-process versus Ray actor compute/RPC cost on synthetic waveforms with one forward and nine CTC losses. It does not establish policy co-residence headroom, real audio I/O performance or end-to-end training overhead. On an H100 80GB, 10-second batch-1 median latency was 7.51 ms in process and 9.72 ms via Ray; batch-4 was 12.76 and 14.39 ms. Peak allocated memory ranged from 762 MiB (10-second batch-1) to 2140 MiB (30-second batch-4). The coordinator selected one GPU-sharing actor per node after reviewing these figures.

Compare final OpenLong WER and insertion/deletion rates to V0D@600 using separate scoring code containing `ab6d6ee9` and `8a690b2a`. Re-score saved validation generations with `tools/openlong_rescore.py`, without decoding again. OpenLong's main metric is `val-core/openlong/macro_p_err`; also report pooled scores, with CORAAL pooled at `val-core/coraal/p_err`. Compute any three-corpus mean using pooled CORAAL offline. Re-score saved V0D outputs at 400/600/800 with the same revision; report both adjacent absolute changes as a rough noise proxy, explicitly not seed noise. Improvement must exceed that fluctuation and have a recording-paired bootstrap 95% confidence interval excluding zero, along with the proposal's insertion/deletion and OpenEN criteria. Older `de22ea9a` scores may remain in an appendix. Report datasets separately, including CORAAL accent bias risks; never start further experiment arms automatically.
