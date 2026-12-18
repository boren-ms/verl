# CNN longform v1（研究线）

更新时间：2026-12-18（Seattle/PST）。此数据用于研究，不是新增官方 benchmark；目录名和源 `lid` 不是独立语言识别结果。

## 格式与解码

- 只使用已发布 `utt_index/en.jsonl`，不生成 `es`。源 SHA256 为 `458de95a114b4d57f4d8ae71d0de6db6114118707166ebbce55fb10aa4ea59c1`。
- 一个 JSONL 行对应一个 sample。`session` 的 parent 是 `episode_id`；`chunk60_90` 的 parent 是唯一窗口 ID，并单独保留 `episode_id`。
- `audio_path` 是原始 `<pack>.audio:<count>:<index>` 字符串的 list，每句一个元素；`segment_reference_texts` 与其等长，`n_segments` 为句数。不保存新 WAV，不插入句间静音，不用原节目音频 offset。
- `speaker`、`speaker_names`、每句 `audio_length` 仅经 `extra_keys` 进入 `extra_info`，不进入解码 prompt。说话人在每个 sample 内按首次出现映射为字符串 `"1"`、`"2"` 等。
- 复用现有 `ASRDataset`、`ASRAgentLoop` 和 OpenLong reference-context 配置：逐句解码，使用前一句 reference，`max_history=1`。逐段输出按顺序拼接，再与整个 sample 的 reference 计算 WER，不是逐句 WER 平均。
- session 跳过的句子与缺失 cue 都紧接下一保留句；断点记入 `cue_breakpoints_json`。一个 episode 仍为一个 sample，断点**不重置 reference context**。窗口在通用名或超过 90 s 的句子处硬断开并重新累计。
- 沿用配置 `data.max_audio_dur=null`，没有额外配置的硬时长上限；这不代表模型上下文无限。该限制若显式设置，作用于单句，不作用于 parent 总时长。
- 现有 loader 会对短于 0.16 s 的句子做 edge padding；这不是句间补静音。audit 分别给出原始时长与新增 padding 时长；本任务不修改 loader。

## 筛选与窗口

通用名规则基于全部输入姓名的频次/时长统计制定，完整名单写入 `audit.json`，全部姓名写入 `speaker_names.csv`。包含 `ANNOUNCER`、`UNIDENTIFIED` 等泛称；精确正则也写入 audit，便于复核。

按 2026-12-18 Researcher 暂定口径，两套均跳过单句超过 90 s 的具名语音。清单完整写入 `_excluded/utterances.jsonl`，保留 `utt_id`、`episode_id`、`audio_length`、`speaker_name`、转写与原始 chunk spec；这不是静默丢弃。`--max-utterance-seconds 0` 可恢复 session 的原口径，方便主人更改决定后重跑；窗口仍必须满足 60–90 s，不能容纳单句超过 90 s 的记录。

窗口按 episode 内 cue 排序，累加至至少 60 s 且不超过 90 s 便收段；不跨 episode，不重复使用任何句子。当前连续 run 的尾巴不足 60 s 时，只能在不超过 90 s 的前提下并入同一 run 的上一窗口，否则丢弃。若当前不足 60 s 的前缀加下一句会超过 90 s，采用相同的并入/丢弃规则，并单独审计 `overflow_prefix`。断点后不会并回断点前的窗口。

所有边界和守恒检查使用 16 kHz 整数帧；分位数规则为排序后的 `floor((n-1)*p)`。audit 分别列出通用名跳过、超长句剔除、episode 尾巴、通用名断点尾巴、超长句断点尾巴和不可填充前缀，不把超长句计作“不足 60 s 尾巴”。缺 cue 只统计已知输入 cue 之间的缺失，不推断未知的节目开头或结尾。

每套 audit 还记录其全部保留句的词速分布（P1/P5/P50/P90/P95/P99），按 `<10 s`、`[10,30) s`、`[30,60) s`、`[60,90] s` 分桶，另列严格低于 60 或高于 300 词/分钟的句数、原始时长及句数/时长占比。词数定义为 `len(reference_text.split())`，时长不含 edge padding；session 覆盖全部保留具名句，窗口统计不包含已丢弃的短尾。这只是对齐风险审计，不增加过滤阈值。

## 发布路径与配置

根目录：`az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/longform_v1/`。

当前发布标记为 **临时版（v1-provisional），不用于训练**。源转写与音频对齐仍需 seed 分层识别核查；正式过滤阈值须经主人确认后重新生成，不能把 loader 验证通过当作声学质量验收。

| 集合 | manifest | 数据 YAML | eval preset |
| --- | --- | --- | --- |
| session | `session/en.jsonl` | `config/data/val_data/openasr/cnn_session_reference_context.yaml` | `eval_cnn_session_reference_context` |
| 窗口 | `chunk60_90/en.jsonl` | `config/data/val_data/openasr/cnn_chunk60_90_reference_context.yaml` | `eval_cnn_chunk60_90_reference_context` |

YAML 路径相对于 `plugins/phimm/src/recipe/phimm/`。实际发布状态、样本数、时长、SHA256 和 dry-run 结果以数据根的 audit、发布回执与 `asr-exp-results` 数据卡片为准，不能把 preview 文件当成完整发布。

## 重现与验证

重计算和所有 Azure I/O 必须在现有远程 GPU pod 的空闲 CPU 上执行，使用 `nice -n 19` 和单线程；不占 GPU、不更改训练环境。独立代码、SQLite、缓存和输出均放在任务自己的目录。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=plugins/phimm/src:.
export CUDA_VISIBLE_DEVICES=''
export VERL_AUDIO_CACHE_ROOT=/tmp/cnn-longform-cache-20261218
nice -n 19 python3 -m recipe.phimm.tools.prepare_cnn_longform \
  --source-file /path/to/cached/en.jsonl \
  --expected-sha256 458de95a114b4d57f4d8ae71d0de6db6114118707166ebbce55fb10aa4ea59c1 \
  --database /tmp/cnn-longform-index.sqlite \
  --output-dir /tmp/cnn-longform-preview \
  --sample-limit 20 \
  --base-commit 9175ba257d2e9f52730ccfcc5e94a873505af94e
nice -n 19 python3 -m recipe.phimm.tools.verify_cnn_longform \
  --directory /tmp/cnn-longform-preview --count 20
```

只有两套各 20 个 sample 的真实 loader dry-run 通过后，才能换一个新 `--output-dir` 并用 `--sample-limit 0` 生成全量 manifest。准备脚本拒绝覆盖已有输出目录，校验源摘要，复用 SQLite 时重新校验源文件，检查句子不重复及音频帧守恒。

dry-run 加载真实 YAML，沿现有 `ASRDataset -> expand_segments -> load_raw_audio -> load_audio` 读取所有句子，核对顺序、句数、逐句精确帧数和 parent 总时长，再把 oracle references 送入现有整 sample scorer 验证零 WER。此检查**不运行模型推理**，oracle 零 WER 不是模型质量指标，也不能证明原始转写声学上正确。

单测：`PYTHONPATH=plugins/phimm/src python -m pytest -q plugins/phimm/tests/test_cnn_longform.py`。
