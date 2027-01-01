# Base3a Qwen ASR on main's agent loop trainer

This package keeps the Base3a model, JSONL data mix, scoring and artifact
extensions on Main's V1 PPO/ReMax stack. It retains the `recipe.phimm` import
namespace while leaving Main's `recipe` submodule intact.

The entry point composes `verl.trainer.config.ppo_trainer` directly through
Hydra. A bundled Hydra search-path plugin registers the recipe and verl config
roots, allowing the main YAML files to be inherited directly.
`config/v2611_dev/base.yaml` declares Main worker/model/rollout settings;
`main/remax_main_base3a_2611r2.yaml` declares the training and validation
manifests, source rewards and row/update contract. Evaluation composes the same
native base. CLI overrides are applied once and remain live in interpolations;
unsupported legacy fields fail during Hydra composition. There is no Python
configuration translation or silent field filtering.

`ASRDataset` implements Main's raw-prompt custom dataset contract directly.
Only the JSONL loaders and transforms used by the retained manifests are
supported. Dataset loading always reads the JSONL and applies its transforms;
there is no recipe-level dataset disk cache. Audio processing/tokenization runs
in the agent loop. The ASR loop
uses Main's registration decorator, and its worker inherits Main's session
scheduling and TransferQueue postprocessing. The trainer subclass retains
corpus metrics, durable checkpoint resume and validation artifacts.

See [REFACTOR.md](REFACTOR.md) for the dependency boundaries, removals and local
validation limits. Historical reproduction reports remain unchanged.
See [REFERENCE_CONTEXT.md](REFERENCE_CONTEXT.md) for parallel segment rollout
with fixed preceding-reference context and its offline data preparation.

## VoiceCodeBench canonical + basic 并列口径

`v2611_dev/eval/eval_voice_code_bench_canonical_basic.yaml` 使用新的
`voice_code_bench_canonical_basic` data_source，reward 为
`openasr_canonical_basic_eval`。它复用原 v2 `data.jsonl` 的
`canonical` 整句和 `entities[].canonical`，音频、SVAD 及 verbatim + lid2
提示均保持不变；现有 `eval_voice_code_bench.yaml` 的 acoustic + OpenASR
英文 normalizer 口径不变。

新 WER 使用 `TN_DICT["basic"]`（whisper_normalizer 的 `BasicTextNormalizer`）
后按空白切词，调用 `kaldialign.edit_distance`，不合并 compound；keyword WER
沿用 `compute_kw_score(text_norm="basic")`。大小写、标点不计错，
`SKU-OLV-4832` 变成 `sku olv 4832`，`$214.77` 变成 `214 77`；
`S K U dash ...` 等 acoustic 拼读不会被改写成 canonical 缩写或数字。

`python -m recipe.phimm.tools.voice_code_bench score` 会在总体及 type/bucket
分组中新增 `canonical_basic_wer`、`canonical_basic_kw_wer` 及对应分子/分母；
所有旧字段（包括 `canonical_wer` 和 `display_kw_wer`）保留原值和原含义。

反事实逐段奖励（默认关闭）、A1/N1 示例配置和 CPU 测试说明见 [SEGMENT_CREDIT.md](SEGMENT_CREDIT.md)。

Install into the existing GPU environment without replacing its dependencies:

```bash
uv pip install --system --no-deps -e . -e plugins/phimm -e plugins/qwen35_audio
uv pip install --system opencc-python-reimplemented==0.1.7 wetext==0.2.1
python -m pytest -q plugins/phimm/tests/test_adapter.py plugins/phimm/tests/test_native_recipe.py
python -m recipe.phimm.preflight trainer.experiment_name=<unique-name>
```

The two pinned text-normalizer dependencies match the source requirements.
Reinstall `plugins/phimm` in existing environments after this update so its
`hydra_plugins` namespace is discoverable before composing recipe configs.
Preflight exercises the Chinese, Vietnamese, and French scorers before model
initialization, including dependencies loaded lazily by the Chinese scorer.

`ASRAgentLoop` uses main's LLM client and TransferQueue worker. Each training
prompt gets one shared greedy baseline before its eight sampled trajectories.
The ASR scorer computes the delta/absolute vote reward. The
trainer passes the baseline score to the standard ReMax advantage estimator.
Validation groups and sorts segments before scoring full parent references;
corpus error rates use summed error/reference counts.

Audio references support dictionaries, plain strings and JSON-encoded settings.
The `audio_path` value in a JSONL row can contain a plain path or a JSON string:

```jsonl
{"audio_path": "clip.wav", "text": "reference"}
{"audio_path": "{\"audio_path\": \"clip.wav#0:5\", \"aresample\": 44100, \"snr\": [0, 12]}", "text": "reference"}
```

Plain files, Blob URIs, archive/chunk references, concatenation and nested
`#start:end` selectors retain their existing formats inside `audio_path`.
Selectors appended after the closing JSON brace are rejected. Only flat
`start` and `end` fields are accepted; nested `time_range` is rejected.
Numbers are seconds; quoted strings ending with `%` are percentages. Both
endpoints must use the same unit. Omitted/null endpoints mean beginning/end.

| `start` / `end` | Selection |
| --- | --- |
| `0` / `10` | First 10 seconds |
| `"10%"` / `"90%"` | Middle 80% |
| `0` / `-1` | Exclude the last second |
| `"10%"` / `"-10%"` | Trim 10% at both ends |

Use the `audio_augment` data block to assign post-load settings without
rewriting source manifests or decoding audio during dataset mapping:

```yaml
post_process:
  audio_augment:
    aresample: 44100
    atempo: [0.9, 1.1]
    volume: [0.8, 1.2]
    highpass: [60, 120]
    lowpass: [6000, 7500]
    equalizer:
      f: [300, 3000]
      t: q
      w: [0.5, 2]
      g: [-6, 6]
    aecho:
      delays: [30, 100]
      decays: [0.1, 0.3]
    snr: [0, 12]
    anoisesrc:
      color: white
```

Each numerical setting, including `snr`, accepts a scalar value or `[min, max]`.
The `audio_augment` block independently samples
values uniformly for each utterance/segment during dataset mapping. Its optional
`seed` defaults to 0; draws depend on the seed and source-row index and are stable
across map worker counts. Audio loading uses the stored values without drawing
new parameter values. `aresample` and
`asetrate` ranges sample integer Hz uniformly, including both endpoints.
`opus.bitrate` ranges similarly sample integer bits/second.
Other ranges sample continuous values in their stated units. `[x, x]` fixes a
value. Direct structured audio references that bypass this block still resolve
ranges at load time. FFmpeg noise realizations use NumPy's worker random state
and remain fresh on each load, even with a fixed SNR. Categorical and boolean
settings remain fixed.

These named FFmpeg filters and options are supported:

| Setting | Meaning / supported options |
| --- | --- |
| `aresample` | Positive integer output sampling rate in Hz; scalar or range |
| `asetrate` | Positive integer declared sampling rate; changes pitch and duration |
| `atempo` | Tempo factor, 0.5–100; preserves pitch |
| `volume` | Nonnegative linear amplitude multiplier |
| `highpass`, `lowpass` | Cutoff Hz, positive and below the sampled Nyquist frequency |
| `equalizer` | `f` Hz, `w` width, `g` dB; `t`: `q` (default), `h`, `o`, `s`, `k` |
| `aecho` | `in_gain`, `out_gain` in 0–1; `delays` in (0, 90000] ms; `decays` in 0–1 |
| `adelay` | `delays` ms, `all` boolean; inserts leading silence |
| `acompressor` | `threshold` amplitude, `ratio`, `attack`/`release` ms, `makeup` multiplier |
| `alimiter` | `limit` amplitude, `attack`/`release` ms, `level`/`latency` booleans |
| `loudnorm` | `I` target LUFS (-70 to -5), `TP` dBTP (-9 to 0), `LRA` LU (1–50) |
| `afftdn` | `nr` noise reduction dB (0.01–97), `nf` noise floor dB (-80 to -20) |
| `afade` | `t`: `in`/`out`; `d` duration seconds, optional `st` start seconds |
| `apad` | Required `pad_dur` seconds; adds trailing silence |
| `areverse` | Boolean; reverses sample order |
| `snr` | Target signal-to-noise ratio in dB; scalar or range; lower adds stronger noise |
| `anoisesrc` | Optional `color`: white/pink/brown/blue/violet/velvet; requires `snr` |
| `opus` | Required `bitrate`: integer bits/second (6000–510000), scalar or range; real libopus encode/decode |
| `reverb` | Exactly one of `manifest` (JSONL catalog) or `rir_path` (path or uniformly sampled path list); optional `wet` in [0,1], scalar or range |

Nested option numbers also accept ranges. For example:

```yaml
post_process:
  audio_augment:
    acompressor:
      threshold: [0.08, 0.2]
      ratio: [2, 4]
      attack: [5, 20]
      release: [50, 200]
    alimiter:
      limit: [0.8, 1.0]
      level: false  # Disable automatic level compensation.
      latency: true
    loudnorm:
      I: [-24, -16]
      TP: -1.5
      LRA: 11
```

Unspecified options use FFmpeg defaults. `aecho.delays` and `decays` ranges
configure one sampled echo tap, rather than a list of multiple taps.
`afade: {t: out, d: [0.1, 0.3]}` fades relative to the actual clip end;
providing `st` uses an absolute start time instead. `asetrate` changes both
pitch and speed; `atempo` changes speed while preserving pitch.

All resampling and enhancement run through FFmpeg subprocesses. Python passes
samples, selects settings and computes the SNR gain; FFmpeg performs all
waveform transformations, RMS measurement (`astats`), noise generation
(`anoisesrc`) and mixing (`pan`). There is no Python waveform-processing
fallback for these operations. Install `ffmpeg` on PATH or set `FFMPEG_BINARY`
to its executable. The training Dockerfile installs FFmpeg. Commands run as
argument lists without a shell.

Processing order: existing decoding/range selection/concatenation → `aresample`
→ `asetrate` → high/low-pass → equalizer → tempo → volume → echo/delay →
compressor/limiter → loudness normalization → denoising → padding → fade →
reverse → measured-RIR reverberation → lossy Opus round trip → sampled-SNR noise → model input conversion to 16 kHz. Thus SNR is
measured against the waveform after all configured effects. White noise uses
FFmpeg's uniformly distributed samples. Noise power is measured on its finite
waveform, then scaled to meet `SNR_dB = 10*log10(signal_power/noise_power)`.
Silence stays silent. The mix is not clipped or peak-normalized. Later model
rate conversion may change SNR.

Duration queries for time-changing effects return a deterministic preview at
the longest configured settings, without consuming augmentation randomness.
Actual training durations come from the processed waveforms. Other duration
queries use the existing header/selector path.

For combined training distortion, use the SC23 preset
`v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_hard`.
It retains the original SC23 data, model, target and CORAAL validation, while
applying these independently sampled settings to every training segment:

```yaml
audio_augment:
  seed: 0
  snr: [-10, 0]           # dB, white noise added after Opus
  aresample: 44100
  highpass: [200, 400]       # Hz
  lowpass: [2800, 3800]     # Hz
  atempo: [0.85, 1.15]      # pitch-preserving speaking rate
  aecho:
    in_gain: 0.8
    out_gain: 0.7
    delays: [40, 150]      # ms, one echo tap
    decays: [0.1, 0.3]
  opus:
    bitrate: [8000, 16000] # bits/second
```

Opus requires an FFmpeg build with the `libopus` encoder. It uses constant
bitrate speech mode, encodes at 48 kHz, and decodes back to the waveform's
pre-codec sample rate and sample count. Ogg codec-delay metadata preserves
alignment; resampling rounding is trimmed/padded only at the end. It adds no
time-stretching beyond configured `atempo` and no echo beyond configured
`aecho`. Compression here means lossy coding, distinct from the existing
`acompressor` dynamic-range filter. This preset adds white noise at uniformly
sampled SNR [-10, 0] dB, with a fresh noise realization per load.

The `remax_fisher_sc23_v0_sr441_hard_v2` preset retains these effects and adds
measured BUT ReverbDB reverberation to every training segment:

```yaml
reverb:
  manifest: az://orngwus2cresco/data/boren/data/augmentation/but_reverbdb_19_06_v1/manifest.jsonl
  wet: [0.5, 1.0]
```

The JSONL manifest has one `audio_path` per RIR; paths can use the existing
`archive.zip!byte_offset:byte_length` reference format. Dataset preparation
reads the catalog once, uniformly selects one RIR per source segment and stores
its scalar `reverb.rir_path` and sampled wet mix with the other settings. The
seed and map-worker determinism follow `audio_augment`. Loading a prepared
segment reuses the selected room; direct references can also specify a single
`rir_path` or a list of candidate paths. These lists select categorical paths,
whereas numeric two-element lists remain uniform numeric ranges.

RIRs must be nonempty finite mono waveforms with positive energy, at most
30 seconds long. They are cached per worker and resampled to the current audio
rate through FFmpeg when necessary. NumPy FFT convolution processes channels
independently. The absolute RIR peak is aligned to the original speech position;
the result retains exactly the pre-reverb sample count, discarding the tail
beyond the segment boundary. The wet signal is RMS-matched to the dry signal
per channel before mixing: `(1-wet)*dry + wet*reverberant`. `wet=1` is fully
reverberant; `wet=0` bypasses RIR loading. Noise SNR is measured after reverb and
Opus. Reverberation changes neither the transcript nor duration-preview bounds.

Prepare the official BUT ReverbDB RIR archive with
`plugins/phimm/scripts/prepare_but_reverbdb.py --archive <download.tgz>
--output-dir <new-directory> --reference-root <blob-directory>`. The script
keeps only RIR WAVs, preserves their original bytes, verifies every ZIP byte
range and emits `rirs.zip`, `manifest.jsonl`, `provenance.json` and attribution.
The provenance records archive/bundle/manifest SHA256 values and per-RIR hashes,
rooms, rates and peak positions. The official dataset page lists CC BY 4.0;
retain attribution and cite Szőke et al., DOI:10.1109/JSTSP.2019.2917582.
The prepared `but_reverbdb_19_06_v1` catalog contains 2,325 original mono RIRs
at 16 kHz from nine rooms. Its adjacent `provenance.json` records the source
archive SHA256 `d0d14cdd626b4b05401027c5a774b4f24369f4ea38f57480c6fc6e04e9f3f5b5`.

The block converts scalar paths to a one-element list of dictionaries and
converts segment lists entry by entry, preserving their order and boundaries:

```yaml
audio_path:
  - audio_path: clip.wav
    aresample: 44100
    atempo: 1.02  # Example stored draw from [0.9, 1.1].
    snr: 7.4      # Example stored draw from [0, 12].
```

Sampled numeric settings are stored as scalar values in the mapped dictionaries.
Integer rates and floating-point effect values use consistent types across sources
so Arrow can align their schemas.

Explicit block settings override existing settings. `audio_augment: {}` wraps
paths without adding effects. Arrow-inserted null optional fields are treated
as unset. Mapping runs after path mapping/field renaming and before caching
and RL formatting. Caching deduplicates physical files and retains settings;
audio loading applies the stored parameters. Source manifests are not
rewritten. The old `audio_load`, `sr`, `snr_db` and `ffmpeg_filters` interfaces
are rejected; use `audio_augment` with named FFmpeg settings instead.

The default U2 cohort uses
`openlong_all_2parents_error_2609r2b_u2.yaml`: 1,085 unchanged audio clips
from eight parent recordings, with the original full reference repeated on
that parent's rows. Grouping metadata is retained, so WER aligns joined new
outputs against the full reference once per parent. All U2 callers use this canonical configuration. `asr.context_aware.enable`
controls decoding separately and is not changed by the scoring default.
Historical independently scored U2 WER is a different metric convention.

The immutable manifests and `manifest_verified.json` can be reproduced without
loading a model using `python -m recipe.phimm.data.u2_full_reference` on an
existing node with Blob access (`--dry-run` validates without publication).
The original inferred text is retained as `legacy_segment_text` for audit.
Cleaned AA retains its original U2 clips; its two endings precede the canonical
chunk manifest by 0.692s and 10.956s. Running jobs retain their launch snapshots.

Training and validation pass the same ordered list of raw segment responses
to the scorer. They share response parsing and text extraction, preserving
independent boundaries for language/format checks when those measures are
configured. Validation retains its configured benchmark scorers and corpus
counts. Both modes select their scorer from the same top-level `reward_map`
and `rewards`; there is no separate validation reward namespace.
The map uses the sample's `data_source` as its key and a registered scorer
name as its value. Without a mapping, the source name itself is used. All
registrations (`path`, `name`, `reward_kwargs`) live in
[`config/reward/asr.yaml`](src/recipe/phimm/config/reward/asr.yaml), loaded by
the base config. Training presets use a `train_` prefix and benchmark presets
use `val_`; these are names in the shared registry, not runtime mode switches.
Validation source mappings are defined in `v2611_dev/base.yaml` and inherited
by training and standalone evaluation. The ReMax training YAML adds only its
training source mappings. Hydra merges them into one `reward_map`, for example:

```yaml
reward_map:
  noisy_ls: train_librispeech
  earning: val_openasr_en
```

Using the same source, responses, kwargs and baseline produces the same
reward in either mode. Aggregate validation text is only prepared for
display after scoring.

All response-scoring entry points accept either one string or a nonempty
ordered list of strings: measure/vote rewards, language-only reward,
OpenASR (English, multilingual and Hindi lattice),
Mandarin/Vietnamese/French expansion, inhouse DTER/EER, non-speech and
foreign-language evaluation. Empty segment strings are retained for checks;
an empty response list or non-string list entry raises an error. Shared text
normalization and alignment counts live in `reward/asr_metrics.py`.
Non-speech and foreign-language
checks require every response to satisfy the sample's task, while retaining
one parent-level reference count.

The adapter retains batch128, LoRA320/640, LR6e-7, two epochs, six-source
mix, validation20/save10, and auto resume. Runtime checks require 55,664 rows
and 868 updates. Main's decoupled token importance correction has cap5 without
batch normalization. Its on-policy loss and gradient are tested against the
source objective; end-to-end quality still requires actual experiment results.

The colocated async Base3a variant keeps the same two-node GPU pool, data,
batch sizes and optimizer settings. It uses one warmup batch and partial
rollout through V1's `colocate_async` scheduler, with the shared ASR metrics
and artifact handling. Select it with:

```bash
python -m recipe.phimm.main_asr_remax \
  --config-path config/v2611_dev/async \
  --config-name remax_main_base3a_2611r2_async \
  trainer.experiment_name=<unique-async-name>
```

The sync/async comparison presets are grouped under `config/v2611_dev/async/`:

- `remax_main_base3a_2611r2_async`: original async settings.
- `remax_main_base3a_2611r2_async_delay16`: two warmup batches and delay tolerance 16.
- `remax_main_base3a_2611r2_sync_no_ngram`: synchronous control with n-gram blocking disabled.

With TransferQueue checkpoint support (version 0.1.9 or newer), the ASR
callback uploads the queue snapshot before publishing the latest-step marker.
Remote resume restores it so completed trajectories survive and in-flight
prompts can be reissued by V1. This preset places the CPU queue storage actors
and trainer controller on the driver node (`asr.colocate_queue_on_driver=true`),
so checkpoint snapshots work with node-local storage. GPU training and rollout
still use both nodes. If disabling this placement to distribute queue storage,
set `trainer.default_local_dir` to a shared filesystem mounted at the same path
on every node. Restored snapshots are cached under that directory.
Older TransferQueue versions retain V1's
fallback behavior without queue recovery. GPU throughput and quality still
need validation in an actual training run.

Random segment variants are grouped under `config/v2611_dev/rand_segment/`.
Select them with `--config-path config/v2611_dev/rand_segment` and `--config-name`:

- `remax_main_base3a_2611r2_sc`: `segment_count: [1, 2]`.
- `remax_main_base3a_2611r2_sc1`: `segment_count: [2, 5]`.
- `remax_main_base3a_2611r2_sc2`: `segment_count: [1, 4]` (inherits the SC preset).
- `remax_main_base3a_2611r2_sl`: `segment_len: [5, 30]` seconds.
- `remax_main_base3a_2611r2_sl1`: `segment_len: [1, 10]` seconds.
- `remax_main_base3a_2611r2_sl2`: `segment_len: [2, 5]` seconds.
- `remax_main_base3a_2611r2_sl3`: `segment_len: [10, 20]` seconds.
- `remax_main_base3a_2611r2_sl4`: `segment_len: [2, 10]` seconds.

These presets inherit `main/remax_main_base3a_2611r2.yaml`, disable duration
cropping, and load prepared offline manifests directly. All 40 concrete segment
presets, including Earnings/FL, async, long-form, merge-then-segment and
continuation variants, use the datasource groups in
`config/data/train_data/offline_audio/`. Identical datasets share a group;
`preparation.json` records each preset's original generation options, ordered
sources, row counts, parity hashes and remote publication checksums. Their
training YAMLs select these manifests directly and contain no `offline_data`
section. Context is controlled by `asr.context_aware.enable`. Preparation plans are
used only when explicitly invoking the offline tool. The manifests are
available under:

```text
az://orngwus2cresco/data/boren/data/Training/offline_audio_alignment_20261117_v1/<task>/source_000.jsonl.gz
```

The SC2, SC2a, FL5, synchronous SC1a and async SC/batch64/PPO4 recipes
also use prepared data. Shared variants reuse existing manifests; additional
partitions are published under
`az://orngwus2cresco/data/boren/data/Training/offline_audio_main_merge_20261117_v1/`.
FL5 retains its minimum of two segments, including for short recordings.

Every generated training row was compared with the former online processing
order. Uploaded manifests were downloaded and checked against both compressed
and original JSONL SHA256 hashes. Gzip changes only storage; `audio_path`
remains an ordered list. Raw input manifests, original effective configs,
duration provenance and preparation scripts are archived under the same root's
`provenance/` directory. Existing offline Random Merge presets continue using
their prepared datasets.

Smart VAD can also prepare an ordered `audio_path` list for each long recording,
keeping the original full reference and writing no audio files. Use
`python -m recipe.phimm.tools.svad_segment --src input.jsonl --dst segmented.jsonl`
with the PHIMM environment, or select `offline_data.svad_segment` in the existing
preparation workflow. See [offline SVAD segmentation](src/recipe/phimm/utils/svad/README.md)
for dependencies, boundary behavior, and configuration. It uses the supported
`file#start:end` selector syntax.

For random splitting during dataset loading, use the `pre_process.random_split`
block (for example, `/data/train_data/rand_split/fisher_rs23`):

```yaml
pre_process:
  random_split:
    count: [2, 3]    # Inclusive, uniformly sampled segment count.
    seed: 42
```

The block only replaces `audio_path` with an ordered list of percentage ranges
covering 0%–100%, using uniform random cut positions. It does not read audio
or duration metadata, enforce a minimum length, or add metadata fields.
Splits are fixed by seed and row index during loading,
so rollouts and the baseline share the same audio. They do not change per epoch.
Use this block before `verl_format` and on scalar, unsplit audio sources.

The existing Random Segment, Smart VAD, and Random Merge transforms run only in offline tools, never in the
training loader's `pre_process` or `post_process` blocks. For a **new** dataset
or segmentation range, start from the raw base with a preparation plan:

```bash
PYTHONPATH=plugins/phimm/src:plugins/qwen35_audio/src:. \
uv run --no-project python -m recipe.phimm.tools.offline_audio \
  --config-dir plugins/phimm/src/recipe/phimm/config/v2611_dev/main \
  --config-name remax_main_base3a_2611r2 \
  --output-dir /shared/prepared/base3a_sc1 \
  +asr_training=context_aware offline_data.random_segment.segment_count=[2,2]
```

Launch training using the generated snapshot:

```bash
python -m recipe.phimm.main_asr_remax \
  --config-path /shared/prepared/base3a_sc1 --config-name training
```

The output directory must be new. It contains fixed `source_NNN.jsonl`
manifests, `train_data.yaml`, `training.yaml`, and `preparation.json` with
settings, counts and hashes. The tool applies raw path/text normalization,
generates the audio lists, then saves rows **before** task information,
foreign-language masking and prompt/reference formatting. Those steps still
run when training loads the prepared rows. Validation inputs, optimizer
budgets, and `asr.context_aware.enable` are preserved. Prepare new datasets with this
tool before training, then launch the generated snapshot or update the preset
to read the prepared manifests directly.

Use a directory accessible on all training nodes. `--blob-root az://...`
sets emitted manifest URIs; upload the generated JSONL files separately before
launching. For new mixes, review merged-parent budgets and expected row counts.
To reproduce an existing preset's data, use its original effective config from
`provenance/original_configs/`; the ready-to-train preset has no active
generation plan. Changing segmentation settings requires regenerating the
manifests, rather than overriding a prepared preset's runtime settings.
For more control, pass Hydra overrides after the CLI options, for example
`offline_data.random_segment.even_split=true`. `+asr_training=multi_segment`,
`+asr_training=context_aware` and `+asr_training=random_merge` select offline
preparation plans. Already-materialized merge presets need no extra preparation.

Each original recording remains one sample with its full reference. An offline
segment plan replaces `audio_path` with an ordered list of selectors:

```yaml
offline_data:
  random_segment:
    segment_count: [1, 2]
    segment_len: null
    seed: 42
```

For exactly two segments, set `segment_count: [2, 2]`. Cut points are random;
for example, `A.wav` can become `[A.wav#0%:35%, A.wav#35%:100%]`, using the
existing audio range format.
Segment counts and cut points are deterministic
for a seed and source-row index. They are sampled during dataset preparation,
so all rollout trajectories and the greedy baseline use the same partition.
Segments cover the entire recording without gaps or overlap. Audio decoding
and range reads happen in the agent worker, not during dataset preparation.
Selectors can also partition an existing `#start:end` audio range or an
archive-backed audio entry.

For `audio_path: a.wav;b.wav`, the worker first concatenates the decoded
waveforms in that order, then slices the combined waveform. A segment can span
the original file boundary. Generated selectors include a full inner range
(`a.wav;b.wav#0%:100%#start%:end%`) so the segment range applies to the complete
concatenation. Dataset preparation does not create a merged audio file.

Alternatively, select duration mode instead of count mode:

```yaml
random_segment:
  segment_count: null
  segment_len: [10, 20]  # Seconds; draw a new length for every segment.
  seed: 42
```

`segment_len` defaults to `null`, selecting count mode. If neither range is
provided, count mode defaults to `segment_count: [1, 2]`. Two non-null ranges
raise an error; when switching the training config to duration mode, set
`segment_count: null` and supply `segment_len`. The old `range` and `max_segment_length` options
are removed. Count mode samples an inclusive integer count and needs no duration
lookup. Cut points are random by default. Set `even_split: true` in the
`random_segment` block to divide the sampled count into equal-duration segments:

```yaml
random_segment:
  segment_count: [2, 2]
  segment_len: null
  even_split: true  # Two halves: [0%, 50%] and [50%, 100%].
  seed: 42
```

The count is still sampled uniformly when its bounds differ. Even splitting
uses the full recording, preserves the original reference, and needs no duration
lookup. It is supported only in count mode; combining it with `segment_len`
raises an error. For the earnings-short SC preset, enable it with
`offline_data.random_segment.even_split=true`.

`min_segment_fraction` is an optional
count-mode-only floor relative to the full recording,
defaulting to `0.1` for random cuts and `0` for even splits, and limited to
`1 / segment_count[1]`. For more than ten possible segments, explicitly lower
this fraction so the requested counts remain feasible.

Duration mode independently draws a new length from `segment_len` for every
segment, rather than choosing one length for the entire recording. Sampling
continues until the remaining audio fits within the upper bound. The final
remainder is retained and may be shorter than the lower bound; a recording
shorter than the lower bound stays as one segment. Segment count has no configured
upper limit in this mode. A degenerate range such as `[20, 20]` explicitly requests 20-second segments
plus the final remainder.

Duration mode first uses the row's `audio_length` (seconds); if absent, it reads
audio header metadata without waveform decoding. Ordinary remote files use
seekable metadata reads; archive and legacy chunk sources inspect the selected
encoded entry using the byte index rather than ChunkManager. Building an index
for an uncached legacy chunk may first localize the encoded chunk to disk;
supplying `audio_length` avoids that IO as well. Existing time selectors are
accounted for when reading duration metadata. `audio_length`, when supplied,
must describe the selected source's duration.

The training loader consumes the saved list unchanged. All sampled rollouts,
greedy baselines and epochs reuse the same saved boundaries; validation is
never randomly augmented. The normal per-segment token limits still apply.

### Locale script hints

Pass an explicit `locale` to `add_task_info` to append MoE's script guidance:

```yaml
add_task_info:
  style: display
  language: Chinese
  lang_hint: true
  locale: zh-TW
```

This produces:

```text
Transcribe the audio clip into text.<audio>
The language is Chinese. Use Traditional Chinese for the transcription.
```

Locale matching is case-insensitive. The MoE mappings cover Bosnian/Croatian/
Maltese Latin script, Kazakh/Kyrgyz/Serbian Cyrillic script, Traditional Chinese
for `zh-TW`/`zh-HK`, and Simplified Chinese for `yue-CN`.
Omitting `locale` or using an unmapped locale leaves the prompt unchanged.
The option applies to `verb`, `lex`, and `display`; it does not infer a locale
from row metadata or convert references or output text.

`language` also accepts hyphenated locale IDs: `zh-TW` resolves to Chinese,
`zh-HK` to Cantonese, and `sr-Cyrl-RS` to Serbian. When `locale` is omitted,
a locale supplied as `language` supplies the script hint too. Known multiword
names such as `Tok Pisin` and `Norwegian Bokmål` remain one language; `en_fr`
and `English French` still describe code-switching.

Set `output_locale: zh-TW` separately to format the assistant reference as
`<src=Chinese><tgt=Taiwanese>` using MoE's output-label convention. `zh-CN`
uses `<src=Chinese><tgt=Mandarin>`; `zh-HK`/`yue-CN` use Cantonese. This changes
the label only, preserving transcript text, foreign-language components, and
explicit translation targets. Leaving `output_locale` unset retains existing
assistant labels, allowing prompt-only comparisons.

The Tier generator passes both locales and retains the prompt produced by
`add_task_info`. Scorer routing remains independent: it uses the actual data
locale, including `sr-RS` and the TER `ha-NE` → `ha-NG` alias. Existing generated
evaluation configurations are preserved; generating a new configuration opts
into this behavior.

### Target-language-only transcription prompts

Use `target_only` to explicitly ask the model to omit speech
outside the configured target languages, without translating it:

```yaml
add_task_info:
  style: verb
  language: English
  lang_hint: true
  target_only: true
```

This adds `Transcribe only speech in English. Omit speech in all other languages
without translating it.` on a new line after the language hint. The flag defaults to false and works
with `verb`, `lex`, and `display`. It requires `lang_hint: true` and explicit
known target languages. Set `language: en_fr` (or `language: English French`)
to allow both English and French; `en_fr_zh` allows English, French, and Chinese.
For example:

```yaml
add_task_info:
  style: verb
  language: en_fr
  lang_hint: true
  target_only: true
```

The prompt ends with:

```text
The languages are English and French.
Transcribe only speech in English and French. Omit speech in all other languages without translating it.
```

For merged audio,
the configured targets take precedence over the source-language union.
The flag guides generation only: it does not filter audio, rewrite reference
text/components, or guarantee model compliance. Prepare references for the
desired transcription policy before using it for training or scoring.

### Random Merge: ordered audio lists

Use `+asr_training=random_merge` with `recipe.phimm.tools.offline_audio`.
This selects ordered-list merging before task information is added, enables
`asr.context_aware.enable=true`, reserves a 2048-token prompt budget and disables
random cuts. The offline plan is:

```yaml
offline_data:
  random_merge:
    max_audio_length: 180
    buffer_size: 100
    seed: 42
    merge_count: [2, 3]
    text_separator: " "
    group_by: [data_source, prompt]
  random_segment:
    enabled: false
```

A random starting utterance and compatible utterances that fit the cap form
one parent, up to a uniformly sampled target count in `merge_count` (inclusive).
Omit `merge_count` for duration-only packing. Packing uses bounded lookahead and chooses the longest fitting
candidate, with random ties. Every input appears once; a leftover remains a
singleton list when the buffer or duration cap prevents a pair. The minimum
count is a target, never a reason to drop a source. Duration uses `audio_length` or audio header metadata; no
waveform is decoded or rewritten. Inputs must be individual path strings;
already concatenated or segmented lists are rejected. An input at or above
the cap raises rather than truncating its reference.

For example, merging two rows produces the following structure (order is the
sampled audio order):

```json
{
  "audio_path": ["A.wav", "B.wav"],
  "text": "hello bonjour",
  "keywords": ["Alice", "Paris"],
  "language": "English French",
  "components": [
    {"language": "English", "target_language": "English", "text": "hello"},
    {"language": "French", "target_language": "French", "text": "bonjour"}
  ]
}
```

The ASR dataset expands this list into two segments, preserving the original
utterance boundaries. B's user prompt includes A's generated transcript text as
`Previous context: {previous context}`. The full joined text is scored
once per trajectory; injected context is not scored twice. Sampled and greedy trajectories retain their own histories.
Do not combine this block with enabled random segmentation.

Text variants follow the same order, keywords are unioned without duplicates,
and language names/codes are normalized and unioned. Existing components are
flattened in order. Missing languages use the source's configured hint, or
English when no hint is given. Merged language unions survive task formatting.
To keep packs monolingual, include `language` in `group_by`.
`source_audio_lengths`, `source_languages`, and `random_merge_source_indices`
align with the audio list. Other producer fields become ordered lists of
JSON-encoded values; `source_metadata_json` retains complete original rows.
Stale producer `gt_output` is regenerated from the merged text/components.
Use `verl_format.extra_keys` for provenance fields needed in rollout details.

Packing changes the number of dataset rows. Mix budgets now count merged
parents; choose an appropriate budget (for example `epoch: 1` per datasource)
and training step target for a new experiment. The merge plan clears inherited fixed row/step assertions. Existing jobs and
their targets are unchanged.

For source-spec-based offline packing, use the same raw preprocessing
before task formatting, then load the resulting manifests without merging again:

```bash
python -m recipe.phimm.tools.offline_random_merge \
  --sources sources.json --output-dir merged_data \
  --audio-format list --merge-count 2 3 --cap 180 --seed 42
```

`sources.json` is a list of `{name, config}` source blocks. The command records
source/manifest hashes, exact-once coverage, duration conservation, count
distributions and JSONL loader roundtrips. Generated YAML runs `add_task_info`
on the merged raw metadata. Enabled merging in `post_process` is rejected.
The `remax_earnings_short_random_merge23_context` Earnings preset uses the
materialized list dataset, 394 optimizer updates and U2 full-parent references
with history decoding. This matches the SC1 context run's update budget; audio
exposure per update differs because a parent contains multiple utterances.

For a matched context-off experiment, use
`remax_earnings_short_random_merge23_no_context`. It reads the exact same
materialized manifests and sets `asr.context_aware.enable=false` for sampled training,
the ReMax greedy baseline AND validation. All three decode without previous context in the user prompt. U2 grouping and full-parent references are retained for WER scoring.
The old preset name `remax_earnings_short_random_merge23_no_train_context` is
an alias with the same shared policy. There is no separate training override.
Use `asr.context_aware.enable` to enable or disable context across all three paths,
and `asr.context_aware.mode` to select how that context is built.

For the same RM23 data and training budget with bias terms, use
`prompt_ctx/remax_earnings_short_random_merge23_prev_bias` for the preceding segment or
`prompt_ctx/remax_earnings_short_random_merge23_full_bias` for up to 1,000 earlier segments in the
trajectory. Each preset has its own experiment name and enables the common-word,
number, and filler filters. Use
`prompt_ctx/remax_earnings_short_random_merge23_prev_bias_unfiltered` to compare
previous segment biasing with all three filters disabled. These config names
are relative to `--config-path config/v2611_dev/earnings`.

### Offline consecutive utterance windows

`offline_contiguous_merge` builds deterministic overlapping windows of two or
three utterances from the same original recording. It groups by
`original_audio_url` and orders clips by `start_seconds + part_start_seconds`.
For FY27 Earnings batches without timestamps, `--order-by auto` groups by the
recording name in `id` and sorts numeric `_segN`/`_partN` suffixes. It uses
timestamps whenever those fields are supplied. Missing segment numbers remain
gaps in the source; no missing utterances or timestamps are invented.
Each recording contributes exactly as many merged samples as original rows;
neighboring utterances are reused, but complete windows are unique. Groups
with fewer than three rows are rejected because they cannot satisfy both
the sample budget and unique-window constraint.

```bash
PYTHONPATH=plugins/phimm/src:plugins/qwen35_audio/src:. \
uv run --no-project python -m recipe.phimm.tools.offline_contiguous_merge \
  --source-config plugins/phimm/src/recipe/phimm/config/data/train_data/quartr_1st23.yaml \
  --output-dir /tmp/quartr_first23_contiguous23
```

Raw path/text normalization runs before merging and task information is added
when training loads the result. `audio_path` is a list; references and language
components follow that list, keywords are a stable union, and source IDs,
timestamps and original records remain available for auditing. Consecutive
means neighboring transcribed clips; silence gaps in the original recording
are not inserted between files. No audio bytes are rewritten.

The full prepared datasource is
`data/train_data/offline_audio/earnings_short_contiguous23.yaml`. It contains
both FY27 Earnings batches and Quartr First23, Second48 and Final38: 25,240
original utterances from 180 recordings produce exactly 25,240 merged samples.
Each source and each recording retains its original sample count. The
standalone `quartr_1st23_contiguous23.yaml` shares the First23 partition of this
bundle. The paired training presets select all five prepared manifests,
retaining the original mix, full-reference U2 validation, batch128 and
394-step budget.

All Earnings presets inherit from `base_earning.yaml`, directly or through
another Earnings preset. This shared base inherits from `../base.yaml` and
defines the Earnings checkpoint, rewards and U2 validation without importing
or selecting training data. Each experiment selects its own training sources
and sampling mix. The long-form presets also define their own training budget.

The paired multi-segment ReMax presets are
`remax_earnings_short_contiguous23_context` and
`remax_earnings_short_contiguous23_no_context` under `config/v2611_dev/earnings/`.
Use `prompt_ctx/remax_earnings_short_contiguous23_full_bias` for Contiguous23
with bias terms from up to 1,000 previous responses and all three filters enabled.
For `max_history: 2`, use `prompt_ctx/remax_earnings_short_contiguous23_text_history2`
for transcript context or `prompt_ctx/remax_earnings_short_contiguous23_bias_history2`
for bias terms. These inherit the full-bias preset and have distinct experiment names.
Use `prompt_ctx/remax_earnings_short_contiguous5_text_history4` for exactly five
adjacent segments per sample and text from up to four previous responses. Its
datasource is `data/train_data/offline_audio/earnings_short_contiguous5.yaml`.
It uses all 24,520 unique five-segment windows from the same 25,240 utterances
and 180 recordings, with no repeated boundary windows. The per-source sampling
budgets match those window counts, giving 382 updates over two epochs at batch
size 128. It reserves 4096 prompt tokens for the audio and transcript history.
Rebuild the windows with `offline_contiguous_merge --merge-mode contiguous5`;
this mode requires at least five utterances per recording and keeps every
consecutive five-utterance window once. The manifests and preparation audit are
under `az://orngwus2cresco/data/boren/data/Training/earnings_short_contiguous5_20261119_v1/`.
They share all five prepared sources and the same ReMax recipe (`n=8`), and set
`asr.context_aware.enable` to true/false across sampled rollout, greedy baseline and
validation. Both retain ordered 2/3-utterance lists and full-parent U2 scoring;
the context-off preset decodes each segment without previous context in its prompt.

Set `data.max_audio_dur: null` when using
these complete lists; `asr.context_aware.enable` controls history for both training and
validation. The sample count is unchanged, while total audio exposure grows
because each output contains two or three utterances.

The tool writes `data.jsonl`, `data.jsonl.gz`, `train_data.yaml` and
`preparation.json`. Multiple `--source-config` paths, or a file containing
multiple datasource blocks, produce `source_000/` and subsequent partitions
plus a combined datasource and preparation record. `--input-jsonl` accepts a
single local source; `--input-map` accepts a JSON map of source URIs to local
manifest files. FY27 Earnings requires `--duration-cache` with normalized
audio-path keys, since the raw manifests omit durations. `--blob-root` selects
the URI written into the datasource. Uploads are a separate operation. The
published bundle and audit are under
`az://orngwus2cresco/data/boren/data/Training/earnings_short_contiguous23_20261117_v1/`.

### Offline packing with concatenated audio

The existing offline preparation command retains its semicolon-based format
for recipes that concatenate and then resegment audio. Use:


```bash
python -m recipe.phimm.tools.offline_random_merge \
  --sources sources.json --output-dir /path/to/output \
  --blob-root az://orngwus2cresco/data/boren/data/verl/my_offline_dataset \
  --cap 180 --buffer-size 100 --seed 42 --workers 32
```

`sources.json` is a list of `{name, config}` objects; each `config` is an
ordinary raw JSONL training-data block. Every entry is packed independently.
Input limits, path mapping, field renaming and tagged-text cleaning retain
the original recipe's behavior. Duration uses `audio_length`,
`audio_duration_seconds` or `duration` when present; otherwise the command
reads audio headers, with a resumable duration cache. No merged audio is
written. All parents are strictly below the cap; leftovers are retained and
oversized individual sources fail preparation.

Each output directory contains `data.jsonl`, `statistics.json` and a
`train_data.yaml` with statistics in comments. The command also creates a
combined data YAML for the regular dataset loader.
Text and transcript variants use the audio order, keywords are unioned, and
components flattened. Other metadata is an ordered list rather than the
first constituent's value. Nullable or structured ancillary values are
JSON-encoded inside those lists; their field names are recorded in the
statistics. `source_metadata_json` additionally retains each original record,
including producer references and original timestamps. `source_audio_lengths`
and `random_merge_source_indices` align with the semicolon-separated paths.
The command audits exact row coverage, total duration and full JSONL loader
roundtrip. For training, use one epoch per merged source rather than retaining
the original short-row sample budgets.

Each segment is transcribed independently with its task prompt and its own
audio: `prompt + segment1 -> response1`, `prompt + segment2 -> response2`.
No previous response or segment is included in the next request. The reward
scorer receives an ordered list of raw segment responses. It extracts and
joins their text for lexical, keyword, punctuation and capitalization
metrics against the original full reference. Language and format checks run
separately on each response and are averaged with equal segment weights;
when a reference lists multiple languages (for example `English_Chinese`),
each header may match any listed language, with matching `src` and `tgt`.
An independent response need not contain all reference languages. Mixed
responses check every header; unsupported or mismatched languages lose credit.
Single-language references retain their existing extra-header penalties.
For all references,
missing or malformed responses remain visible to these checks. Combined
metrics (`word_lang`, `char_lang`, `word_fmt`) use those averaged checks.
Only model response format 2609 is supported; omitted versions default to
2609 and other configured versions raise an error.
ReMax likewise generates all greedy segment responses and scores them as one
sample before sampled trajectories start. The agent returns independent
outputs through Main's multi-output interface (`uid_session_segment`), each
with the shared sample reward and its original generated IDs, logprobs and
audio features. Actor loss uses each segment's independent context and the
existing sequence/token aggregation; samples with more segments contribute
more segment loss terms. Dataset length, source mixing budgets and
`max_samples` continue to count original recordings. Segment count can thus
increase actor work and optimizer minibatches without increasing prompt count.

Sampling passes `ngram_size=15` and `window_size=512` to the registered
DeepSeek processor. The configured window now takes effect for sampled
rollouts, greedy baselines and validation. This deliberately corrects the
source's `ngram_window` spelling, which was ignored and resulted in a
100-token window. Validation inherits the training no-repeat settings unless
its custom settings are overridden; greedy baselines use the validation path
and its 512-token response limit.
It also preserves the source LLM's seed0 on every replica and raw rollout
log probabilities, rather than inheriting main's seed42 and processed scores.

For an already synced two-node Ray pool:

```bash
python plugins/phimm/submit.py --submission-id <unique-id> \
  trainer.experiment_name=<unique-name>
```

The submission ID is also the default experiment name; an explicit
`trainer.experiment_name=` override takes precedence. Select a grouped preset
with, for example, `--config-path config/v2611_dev/long --config-name
remax_main_base3a_2611r2_sl_long5`. Config paths are relative to the recipe
module. Sync and install editable packages on every GPU node before submitting
(see installation above); the submitter sets source paths for driver and
workers but does not install dependencies or verify cluster capacity.

Initial validation can be checked separately with `trainer.val_only=true`
and a separate experiment name. It does not replace the training run.
After the final checkpoint is exported and verified, full evaluation uses:

```bash
python plugins/phimm/submit.py --evaluate --submission-id <unique-eval-id> \
  trainer.experiment_name=<unique-eval-name> \
  actor_rollout_ref.model.path=<verified-merged-HF-path>
```

The evaluation manifest retains the reference run's 35 datasets, including
`eslo_telephony_fr` and `accueil_ubs_fr` from its producer revision
`965a025ac220c91305aa762bdb176697b55e0fb5`. The current development branch's
generic manifest omits these two reference datasets.

For context-aware OpenLong evaluation, select `eval_openlong_context_zip`:

```bash
python plugins/phimm/submit.py --evaluate --submission-id <unique-context-eval-id> \
  --config-name eval_openlong_context_zip \
  asr.context_aware.validation_source=generated \
  actor_rollout_ref.model.path=<verified-HF-path>
```

This evaluates the complete Earnings21, Earnings22 and CORAAL parent groups.
Segments run in timestamp order within each recording. The immediately
preceding segment's transcript text is appended to the next user prompt as
`Previous context: {previous context}` before applying the chat template.
Language headers, ASR formatting tags, and nonspeech markers are removed using
the standard transcript extractor. The assistant turn starts empty. The first
segment has no context line; context resets between recordings, and recordings
can run concurrently. Only newly generated tokens are scored, with raw response
formatting preserved for reward checks. By default, only the immediately previous
response's text is carried forward. Set `asr.context_aware.max_history`
to include more responses. Saved
`asr_detail.previous_contexts` saves the complete appended instructions, including
their prefixes, aligned with `segment_outputs` for auditing.
Override the instruction before the generated context with
`asr.context_aware.prefix`, passed to `ContextPrompt(..., prefix=None)`.
The object owns both context history and construction of the appended instruction.
For example, to match the original Prompt @800 training wording:

```yaml
asr:
  context_aware:
    enable: true
    mode: text
    max_history: 1
    prefix: "Previous segment transcript (for context):"
```

This appends `Previous segment transcript (for context): <generated transcript>`
to the final user turn. The prefix is stripped and joined to the context with one
space. `null` retains the default instruction for the selected mode; an empty
string appends the context alone. The override also applies to bias
mode, preserving its extracted terms. No instruction is appended when context
is empty, including the first segment of each recording.

The preset reserves 2048 prompt tokens for audio and context together and raises
an error on overflow.

The shared option `asr.context_aware.enable=true` enables this behavior in both
training and validation. For training, use `+asr_training=context_aware` on
the normal training config and set a unique `trainer.experiment_name`. This
selects the offline multi-segment plan (one or two random segments per sample)
and reserves 2048 prompt tokens. Materialize it before launching training. Context stays within each sample's
ordered `asr_segments`; it never crosses unrelated or shuffled training
examples. Set `offline_data.random_segment.segment_count` to choose another supported
segment count, or enable the flag directly on an existing multi-segment config.
Single-segment samples have no preceding context.

Generated context can decode a recording as independent parallel chains. Set
`asr.context_aware.chain_size=N` to process segments `1..N`,
`N+1..2N`, and so on concurrently. Each chain decodes sequentially with its
own initially empty history; `max_history` still controls the previous responses
retained inside that chain. For example, with `N=3`:

```text
segment 1 → segment 2 → segment 3
segment 4 → segment 5 → segment 6
segment 7 → segment 8 → ...
```

The default `-1` keeps the full recording serial. `1` decodes all segments
independently, without history. A positive N at least as large as the recording's
segment count also keeps one serial chain. The final chain can be shorter.
Outputs and saved previous-context instructions retain original segment order.
This setting applies to generated context in sampled training, the greedy
baseline and validation, in both text and bias modes. Reference and disabled
context retain their existing behavior. Resetting context at chain boundaries
changes recognition inputs; comparisons should record this setting. This limits
chain length, not the number of concurrent requests; the rollout server controls
execution capacity.

Context settings live in one mapping:

```yaml
asr:
  context_aware:
    enable: true
    mode: bias
    max_history: 1
    chain_size: -1  # Set N for independent parallel chains of up to N segments.
    filter_common: true
    filter_numbers: true
    filter_fillers: true
    max_terms: -1  # Unlimited; set a positive integer to cap words/terms.
    common_words: []
```

A legacy boolean `asr.context_aware` is still accepted and uses the default
`text` mode when enabled. With `asr.context_aware.enable=true`, choose:

| `asr.context_aware.mode` | Context placed in the user prompt |
|---|---|
| `text` (default) | Cleaned transcripts of the selected previous responses, oldest to newest, separated by newlines; a positive `max_terms` keeps only the last T words. |
| `bias` | Words and short capitalized phrases extracted from the selected previous responses. |

`max_history` sets the response window for **both** modes. Use `1`
for the immediately previous response, `3` for the latest three, or `1000` for
up to the latest 1,000. It must be a positive integer when specified. Empty,
nonspeech, and fully filtered responses still count toward the window and
evict older responses. History resets for each recording or training sample.
For example, `mode: text` with `max_history: 3` includes the latest
three cleaned responses; `mode: bias` with `max_history: 1000`
builds a bias list from up to 1,000 earlier responses.

`max_terms` defaults to `-1`, which leaves words and terms
uncapped in both modes. Set a positive integer T to enable a cap. In
`text` mode, it keeps the last T whitespace-delimited words after
combining the response window. Repeated words count separately; punctuation
and whitespace within the retained suffix are preserved. This can trim part
of the oldest retained response. In `bias` mode, it caps distinct extracted
terms instead.

The default window is one response. Only `text` and `bias` modes are supported.
The previous-bias presets use `mode: bias` with `max_history: 1`; the full-bias
presets use `mode: bias` with `max_history: 1000`.

Bias mode uses the MoE format:
`Pay extra attention to the following phrases/words: *OpenAI*, *Qwen*, *Microsoft Research*.`
The line is appended after the existing audio marker and any language hint.
The builder preserves internal hyphens and version dots in the displayed terms,
deduplicates case-insensitively and ignores punctuation when deduplicating,
and omits the line when no terms remain. Bias terms are ordered by their most
recent occurrence, including within a segment. A positive `max_terms` limits
the number of distinct terms; `-1` keeps all eligible distinct terms in the
response window. Common English words, numeric terms, and hesitation sounds
such as `uh`, `um`, `erm`, and `uh-huh` are filtered by default. Set
`filter_common`, `filter_numbers`, or `filter_fillers` under `asr.context_aware`
to `false` to disable each filter independently. Mixed terms like `3M` and
`GPT-4` are eligible either way. For example, `GPT-4`, `Q-wen`, and
`1-800-FLOWERS` keep their hyphens in the prompt.
When common-word filtering is enabled, extend the English filter with
`asr.context_aware.common_words=[word1,word2]`. Adjust the cap
with `asr.context_aware.max_terms` (default `-1`, no cap). This cap is independent of
`max_history`: in bias mode it limits distinct terms after combining the selected
responses, not the response count or token count.
In both modes, the complete prompt must still fit its token limit; context is
not automatically trimmed to fit that limit. In the saved
`asr_detail.previous_contexts`, bias mode records the instruction and formatted
term list.

For Earnings Short SC1, select
`--config-path config/v2611_dev/earnings --config-name remax_earnings_short_context_aware`.
This inherits the Earnings Short baseline data and training budget, enables
segmentation explicitly, and uses exactly two segments with a random cut per
full clip. Context is enabled for both training and validation.

Sampled rollouts and ReMax greedy baselines each build their own context from
their own generated transcript text. Context belongs to the user prompt for both the
rollout server and actor: only new response tokens retain response masks and
rollout logprobs and contribute to the policy loss. All segments share the
single parent-level outcome reward. The default remains independent decoding
(`asr.context_aware.enable=false`).

The recipe selects the installed NVIDIA CUDA runtime matching PyTorch's CUDA
major version. The source branch's explicit-runtime helper is reused in the
Qwen general plugin because TileLang can load an incomplete `libcudart_stub.so`
that vLLM 0.24 would otherwise select for its sleep allocator.
The HF package initializes optional FlashInfer IPC before importing the model,
because spawned workers unpickle its config before vLLM loads general plugins.
`plugins/qwen35_audio/tests/test_cuda_import.py` exercises that spawn order and
checks both CUDA consumers against the installed CUDA major version.

Azure model downloads are cached atomically per node. Every FSDP rank uploads
its own checkpoint files before the driver publishes the latest-step marker.
The callback also uploads dataloader state; auto resume prefers the committed
remote step. Validation JSONL and metric JSON files are uploaded to the unique
experiment's `val_data_gen` directory.

Required quality gate: at every compared dataset, the reproduced error rate
may regress by at most **0.1 percentage point**. Missing datasets or mismatched
reference denominators do not count as a pass. Reference scores must use the
same normalization as reproduced outputs.

### SPGI display 方向 A：默认关闭的 clean(greedy) 候选

2026-12-29 20:15 PST 批准的严格双臂配置位于 `config/v2611_dev/v2_release/`，名称为 `remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_dispclean_v4_deadlock_{c0,a1}_200.yaml`。两者继承 iter3，保留 D_2400 HF / KL ref、r320/α640、lr=1.6e-6、warmup=20、full_batch=false；共享 200 步 scheduler horizon、`VERL_FUSE_OLD_LOG_PROB_REF='0'` 和只读探针。A1 唯一训练差异是 `asr.display_clean_injection.enable=true`；实验名及派生输出/cache 路径分别隔离。`trainer.total_training_steps=20` 可用于同一配置的冒烟检查；因 `warmup=20`，这 20 步全程处于 warmup，且最后一步会触发终局保存/验证，只能验证管线和探针，不能代表 200 步 cosine 衰减段。

生产版 `clean_v4` 来自 `asr-exp-results@847d513831f4b619e890a4f93e95d23886b70a62:reports/2026-12/prod-jprime-spgi-display-plan-20261225/scripts/clean_v4_generate.py`，包括最终生效的 `KEEP_DOUBLE` 和 surface guard。只允许六个英文 display 数据源（Earnings、Quartr、Fisher 的 org/sc23）；还要求行元数据 `language=English` 及英文结构头。`verb`、日语、其他来源不构造候选。纯空白或标点整理不触发。保留生产规则的已知边界行为，例如 `Only you know, John, the answer.` 会产生删除候选，最终是否接受仍由参考口径下的净提升门槛决定。

每个 parent 仍正常生成 16 条 rollout 和已有 greedy，不增加 vLLM 请求。A1 仅在候选有效时替换最后一槽，否则保留该槽原采样；接受时会丢弃它已生成的采样结果。候选逐段保留 header、末尾 special stop IDs 和模型版本信息，并沿候选自身的 generated history 重建 prompt/audio features。任一段重 tokenize 超过 `response_length`、无法原样 round-trip，或候选 history 重建引起 prompt 超长/明确的候选输入拒绝时，整组原子回退，保留原第 16 条普通采样和全部分段，不截断候选；OOM、服务和未分类程序异常继续抛出。

候选和 greedy 在同一个 greedy baseline 下分别重评，`Δlex = candidate_score - greedy_self_score`，抵消 `asr_vote` 的 lang/fmt 绝对分常量（当前配方为 +0.05）。仅接受 `Δlex > 0`；注入与普通轨迹都保留真实 scorer reward（当前配方为 `0.05 + Δlex`），原 greedy baseline tensor 不变；标准 ReMax 后只对注入物理行的有效 token 把实际 advantage 截到 `[0, adv_cap]`，严格限制 `0 < adv_cap <= 0.5`（默认 0.5）。old-logprob forward 后只对这些行覆盖 `rollout_log_probs = old_log_probs`。融合 old/ref、bypass、OPD、CF、ReMax RMS 等不支持组合会明确拒绝启动。

训练指标前缀 `display_clean/` 包含 `eligible`、`triggered`、`trigger_rate`、`guard_rejected`、`too_long`、`header_rejected`、`input_rejected`、`nonpositive_delta`、`injected_parents`、`injected_rows`、`delta_lex_mean`、`advantage_mean`、`advantage_clamp_frac`、`on_policy_you_know_mean`、`on_policy_you_know_variance_frac`。parent 计数只记录一次，段行计数另列；零方差探针按 eligible parent 汇总替换前完整 16 条 on-policy 样本。`display_clean/est_mini_batches` 仅以物理行数和原 global actor mini-batch 大小估算每步 mini-batch 数，不表示实际 optimizer update 计数。C0 的 `probe=true` 仅增加只读 rollout 侧触发率/you know 零方差统计及上述 trainer 标量，不替换 actor worker、不包装 loss、不增加 all_reduce、不改 rollout 轨迹；旧配置或 `enable=false, probe=false` 不启用这些探针。

基类 `super()._compute_old_log_prob()` 的通用 debug 指标在覆盖注入行占位 0 logprob 之前统计，可能混入合成占位误差；排查注入行 ratio 时应区分这些指标与覆盖后实际参与 rollout correction 的 logprob。

定向 CPU 检查：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=plugins/phimm/src:. python -m pytest plugins/phimm/tests/test_display_clean_injection.py -q
```

这些检查不验证 GPU 内核、vLLM 服务或实际识别收益；GPU 冒烟和训练应等待独立 reviewer 审阅后由调度者启动。

#### A2：默认关闭的 verb 反事实护栏

`config/v2611_dev/v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_dispclean_v4_deadlock_a2_200.yaml` 继承 A1，唯一训练语义差异为 `asr.display_clean_injection.verb_guard.enable=true, neg_cap=0.10`；实验名及派生输出/cache 路径隔离。C0/A1 的该开关默认关闭，旧配置缺省亦关闭，不增加 verb 字段或指标。护栏依赖主注入开关，校验有限 `0 < neg_cap <= 0.15` 并沿用全部 fail-closed 限制；不支持 standalone verb 注入。

A2 仅匹配 `earnings_org`、`earnings_sc23`、`quartr_b2_1st74_org`、`quartr_b2_1st74_sc23`、`fisher_org`、`fisher_sc23` 且 `extra_info.language=English`。逐段保留 `<src=English><tgt=English>\n<VERBATIM>\n` 及可选同名关闭标签，只对正文使用原生产 cleaner；同 baseline 重评后仅 `Δlex < 0` 接受。复用第16槽普通采样兜底及多段原子回退，不增加 vLLM 请求，不构造 GT 恢复轨迹。display 候选及其 reward/advantage 口径保持 A1。

verb 注入保留真实 scorer reward（可能仍是 `0.05 + Δlex > 0`）与原 greedy baseline；标准 ReMax 后仅其有效 token 显式赋 **F2：`A_verb = clamp(Δlex, -neg_cap, 0)`**，padding/非有效位置为0。这是有意的 verb advantage shaping，避免微负差被 +0.05 常量抵消；与 display 分流处理，不能先对所有注入行做非负 clamp。两类注入都在 old-logprob forward 后覆盖 rollout logprob。“对称”指候选与门槛方向，替换原 +0.05 槽位后的净梯度并非严格等幅。

A2 在 `display_clean/` 下另记 `verb_eligible`、`verb_triggered`、`verb_trigger_rate`、`verb_nonnegative_delta`、`verb_guard_rejected`、`verb_too_long`、`verb_header_rejected`、`verb_input_rejected`、`verb_injected_parents`、`verb_injected_rows`、`verb_delta_lex_mean`、`verb_advantage_mean`、`verb_advantage_clamp_frac`、`verb_on_policy_you_know_mean`、`verb_on_policy_you_know_variance_frac`。parent只计一次，行/优势统计剔除padding；clamp比例检查原净差低于 `-neg_cap`，零方差探针使用替换前完整16条普通样本。原 display 桶明确排除 verb 注入，不混算正负均值；不开护栏则不输出新增 verb 指标。没有 actor worker/loss 替换或新增 all_reduce。
