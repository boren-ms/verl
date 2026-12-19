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

历史 v1、v1a 跳过单句超过 90 s 的具名语音（6,606 句），源清单写入 `_excluded/utterances.jsonl`。主人于 2026-12-18 PST 更正：v1a.1 恢复其中不超过 300 s 的句子，按下文逐片处理；超过 300 s 的本次暂不对齐，列入人工修复清单。历史版本不改。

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

## v1a：约 30 s 重分段（研究线）

v1a 使用独立根 `az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/longform_v1a/`，不改动临时版 v1。源自 v1 的全部 1,901 条 `40<d≤90 s` 具名句需要对齐，合计 116,803.131 s；其中 344 条处在 `40<d<45 s` 的边界区间。发布前必须完成远程对齐、两套各 20 个 sample 的真实 loader 验证及发布回执核验。

- 短句按顺序贪心紧拼，加入下一句超过 40 s 时收段；可跨说话人，不能跨通用名或被剔除句。仅缺失 cue 的位置仍紧拼。
- 长句音频按 `n=max(2,round(d/30))` 整数帧等分，`#start:end` 单位为秒，切点不找静音、不移动。`40<d<45 s` 强制切两段，保证各段约 20–22.5 s。段内再用 `;` 拼接，不新增音频包或静音。
- Qwen3-ForcedAligner-0.6B 对原长句完整音频与完整参考对齐；按原始空白词所对应时间跨度的中点分配文本，保留原词序和标点。纯标点词附相邻词。零时长词保留并记录，不单凭零时长删词；对齐不能证明参考文本声学上正确。
- 对齐失败、时间戳非法、词映射不一致或某个等分段无词时，整句剔除并硬断，写入 `excluded_alignment.jsonl`。主人最终另定 `--min-aligned-split-wpm 20`：仅对成功对齐长句的合并前切片检查词速，严格小于 20 时只删该片的音频区间和参考，其他片照常保留，删片处不硬断；若所有片均被删，整句自然消失。逐片清单 `excluded_low_wpm_slices.jsonl` 记录 `utt_id`、parent、区间、文本、词速和原因，audit 单独报告片数、时长，包含该损失核对帧守恒。
- 不切分的短句不按词速过滤，也不按 `<60` 或 `>300` 词/分钟筛句；`--max-segment-wpm` 保持未设置。audit 分别报告最终解码段及过滤前的对齐切分段词速分布，`<60` 和 `>300` 计数仅供检查，不代表新增过滤。原节目缺口即使超过 5 s 也不新加硬断，仍紧拼且不补静音。
- run 结尾不足 20 s 的尾段仅在并入上一段后不超过 45 s 时合并，否则保留并审计。60–90 s 集保留 v1 的窗口身份和原边界；对齐剔除后不足 60 s 的窗口不跨窗补音，单独统计。
- `segment_reference_texts` 与 `audio_path` 等长且非空，parent `text` 等于各段文本顺序空格拼接；评分依然只用拼接 hypothesis 对 parent text。数据亦可用于 reference-context，但当前 eval preset 不启用 context。
- `speaker`、`cue_indices`、`source_utt_ids`、`source_start_ms/end_ms` 变为每段嵌套 list；`segment_provenance_json` 每段保存各子句的 speaker、相对段的 start/end/audio_length、原始源句时间、相对原 chunk 的 source_offset_start/end 和 split_origin。源句时间与 chunk 内部切片偏移分开保存，不混淆节目时间与紧拼时间。
- `segments_from_merge` 和 `segments_from_split` 可以重叠：一个切片与短句合并的段同时属于两类。audit 保证源输入帧数等于保留帧数加剔除帧数。

v1a 的 `eval_cnn_{session,chunk60_90}_v1a` 直接继承 `v2611_dev/opt_base.yaml`，不再继承原 eval/reference-context preset。实际 `asr.context_aware.enable=false`、`validation_source=null`、`max_history=1` 均来自 base 的继承值，不添加局部覆盖；保留 opt_base 的 `val_batch_size=512`、`max_num_seqs=128`、`max_num_batched_tokens=32*data.max_model_length`、compilation mode 3 和关闭 CPU offload。

```bash
python -m recipe.phimm.tools.prepare_cnn_longform_v1a \
  --input-dir /path/to/verified-v1 --candidates /tmp/cnn-candidates.jsonl
python -m recipe.phimm.tools.align_cnn_longform \
  --candidates /tmp/cnn-candidates.jsonl --output-dir /tmp/cnn-alignments \
  --model /path/to/revision-pinned-qwen-snapshot --rank 0 --world-size 8
nice -n 19 python -m recipe.phimm.tools.prepare_cnn_longform_v1a \
  --input-dir /path/to/verified-v1 --alignments /tmp/cnn-alignments \
  --output-dir /tmp/cnn-v1a-preview --sample-limit 20 \
  --min-aligned-split-wpm 20 --release-status v1a \
  --base-commit 26252aec4051257eaee24879485d1e9c591e4f78
nice -n 19 python -m recipe.phimm.tools.verify_cnn_longform \
  --directory /tmp/cnn-v1a-preview --version v1a --count 20
```

正式 v1a 必须显式传 `--min-aligned-split-wpm 20 --release-status v1a`；最低阈值默认保留 `None`，用于复现历史未过滤预览，不能把省略阈值的运行当成最终规则。发布回执记录实际生成命令和阈值，audit 的最低切片过滤与旧最高词速过滤分别标记，并区分过滤前切片统计与最终合并段统计。

对齐进程必须使用隔离环境和任务保留 GPU，不能修改共享训练环境；八个 rank 各占一张已授权 GPU。全量准备使用默认 `--sample-limit -1`，不可把 preview 当全量发布；下载模型和所有 Azure I/O 均放远程节点。当前文档仅描述实现与验收要求，实际完成状态以回执为准。

## v1a.1：有界时间戳和人工修复清单

`align_cnn_longform` 使用 segcredit 的 `duration_bounded_align`：在 argmax 前屏蔽超过真实音频时长的时间格，不事后 clamp、不补音频、不改原文。metadata 中的 `timestamp_policy=duration_bounded_logit_argmax` 防止错误复用旧裸调用 journal；失败记录也保留可取得的 spans 与 raw/bounded bins 供审计。
40–90 s 句有界后仍有空片、时间戳非法等失败仍整句删除，成功句的 `<20 WPM` 切片只删该片。主人更正后，同版纳入 6,538 条 `90<d≤300 s` 句，317.132 音频小时：完整句只对齐一次，`n=round(d/30)` 等分，空片及 `<20 WPM` 片各自删除，其余片保留；时间戳非法仍整句删除。68 条 `d>300 s`、9.908 小时本次暂不对齐，不把整句参考复制给粗切窗口。

session 按原 cue 顺序恢复这些句子，沿用同一节目身份。已有 chunk 窗口保持原身份及边界；每个 >90 s 句的保留片另外按累计 60–90 s 组成附加窗口，末尾不足 60 s 也保留。附加 ID 使用 `<episode>/gt90_cue<cue>/window<index>`，不跨原句，audit 单列条数及帧数。删片处不硬断、不补静音；每组 examples 两行尽量含一条实际保留 >90 s 片的样本。opt_base 配置不变。

```bash
nice -n 19 python -m recipe.phimm.tools.prepare_cnn_longform_v1a \
  --input-dir /path/to/verified-v1 --alignments /tmp/cnn-bounded-alignments \
  --output-dir /tmp/cnn-v1a1 --min-aligned-split-wpm 20 --release-status v1a.1 \
  --base-commit 26252aec4051257eaee24879485d1e9c591e4f78
nice -n 19 python -m recipe.phimm.tools.prepare_cnn_repair \
  --input-dir /path/to/verified-v1 --alignments /tmp/cnn-bounded-alignments \
  --release-dir /tmp/cnn-v1a1 --expected-gt90-count 6606
```

发布前把旧版及其原始 `publish_receipt.json` 完整保留到 `longform_v1a/_versions/v1a/`，新版本标记为 `v1a.1`，正式覆盖 canonical 路径前先完成两套各 20 条真实音频的 opt_base loader dry-run。回执须记录生成命令、最低阈值、时间戳策略、版本变更、旧版位置及全部文件读回 SHA256；不能把 oracle 打分链路检查称为模型推理 WER。

`longform_v1a/_repair/to_fix.jsonl` 每行唯一 `(utt_id,reason)`，一个 reason：`alignment_empty`、`alignment_invalid_timestamp`、`low_wpm_slice`，以及 `gt90s_empty_slice`、`gt90s_low_wpm_slice`、`gt90s_invalid_timestamp`、`gt90s_over_aligner_limit`。逐片删除的三类有 `removed_ranges`，坐标相对整句音频开头；节目时间仍为 `source_start_ms/end_ms`。同一 >90 s 句若同时删空片和低词速片，会各列一行，区间分别归属对应原因；两套数据的重复记录会去重。按原因统计整句小时数另报实际删片时长，混合原因的整句时长不能直接相加当作唯一音频。姓名还原、字段说明和修复任务见旁边中文 README；未分类的对齐失败使导出报错。
