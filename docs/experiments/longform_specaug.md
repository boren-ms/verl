# Long-form L1: training rollout waveform masking

Last updated: 12/11/2026

Preset: `v2611_dev/earnings/prompt_ctx/remax_2611s3a_sc23_v0d_specaug.yaml`.
It inherits V0D, enables waveform masking, and caps training at 600 optimizer
steps with validation every 200 steps on two nodes of eight GPUs each.
The derived preset aligns `asr.expected_training_steps` with the 600-step cap.
This field is read only by the dataset/target guards in the trainer and preflight;
it does not configure a schedule. V0D uses constant learning rate with zero
warmup steps and zero warmup ratio, so changing the stop target does not alter
the learning-rate sequence. Data mixing and sampling depend on their unchanged
seed and quotas, generated context uses unchanged absolute-step policy, and
the KL/entropy coefficients have no target-dependent schedule. Step 600 already
falls on both save and validation intervals. V0D itself retains its 1025 steps.
Install the recipe's `rollout-augment` optional dependency for SciPy band-stop
filtering. Existing recipes default to `asr.rollout_augment.enable=false`.

Each segment uses a stable SHA-256 seed over `extra_info.id`, its ordinal in the
parent, and the absolute global step. The seed excludes session IDs, decoding
parameters, and generated text, so all eight sampled trajectories and the ReMax
greedy baseline see identical waveforms. The processor retains actor features
from exactly the waveform sent to vLLM. Generated history follows the existing
policy. True validation never applies masking, including when augmentation is
enabled in the training config.

With probability 0.5, apply two random band-stop filters (width 0–400 Hz within
100–7000 Hz), followed by one zeroed interval per complete five seconds of audio
(duration 0–0.4 seconds each). Filtering precedes time masking to preserve exact
zeros. The waveform length, sampling rate, and dtype remain unchanged; cached
source audio is never mutated. Missing training identity fails rather than
silently choosing a different seed.

Checks:

```bash
PYTHONPATH=plugins/phimm/src:. python -m pytest plugins/phimm/tests/test_rollout_augment.py plugins/phimm/tests/test_agent_loop.py plugins/phimm/tests/test_native_recipe.py -q
```

The experiment uses the spelling normalization introduced by `de22ea9a` for
both L1 and offline rescoring of existing V0D outputs. Compare L1@600 against
V0D@600 using paired recording bootstrap confidence intervals. V0D@400/600/800
adjacent checkpoint differences provide only a rough fluctuation estimate,
not an estimate of variation across seeds. C1 is outside this experiment's
approved resource budget and must not be launched. Training beyond 600 steps
and additional full-suite GPU evaluation require a separately approved stage.
