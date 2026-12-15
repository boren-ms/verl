# 非语音测试集 FSD DTEST：评测接入与 seed vs V4A 误输出分析

`nonspeech_fsd.yaml` 是 FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts 的 16k 和 8k 两个版本，
对应两个 data_source：`nonspeech_fsd`、`nonspeech_fsd_8k`。评测入口是
`v2611_dev/eval/eval_nonspeech_fsd.yaml`。这个测试集的参考全部为空，因此指标是 SER：
只要模型有输出，这一条就算 1 个错。打分用 `recipe/phimm/reward/asr_eval.py:non_speech_eval`（`n_ref` = 1），
语料级 `p_err` 就是 SER。eval yaml 打开了 `si_empty: true`（2026-12-15 起）：按 SpeechInsights 的规则判空，
只含标点或只含英语语气词（Yeah、Mm、Uh、Ah、Huh 等）的输出算空，和 MoE 看板的 SER 同口径。
不开 `si_empty` 时是原来的口径，清理后输出非空就算错。两种口径的对照见“复现 MoE”一节。

> **数据发布状态（2026-12-14）**：已发布，eval yaml 可以直接跑。核对结果见文末“发布清单”。

全文的收益都按 1 - B/A 计算（A = seed，B = V4A）。

## 结论（2026-12-14 新链路验证后；2026-12-15 复现 MoE）

> **2026-12-15 更新：新链路已复现 MoE 的 SI SER。** 16k 上 42000 是 4.70%（MoE 4.73%），V4A 是 0.23%（MoE 0.24%），
> 逐条一致率分别为 99.80% 和 99.99%。8k 只把重采样换成 MoE 用的 resample_poly，V4A 是 4.59%（MoE 4.58%），
> 42000 是 36.76%（MoE 36.77%）。eval yaml 现在默认按 SI 口径判空。详见“复现 MoE”一节。下表仍是默认口径（不开 `si_empty`）。

用本 eval yaml 在 1×8 H100 上跑了两个模型：PROD seed s3/15 和 V4A。下表是 `non_speech_eval` 的 SER，收益以 s3/15 为 A：

| data_source | 42000（MoE 旧结果，lid2） | s3/15（新链路） | V4A（新链路） | 收益 |
|---|---|---|---|---|
| `nonspeech_fsd`（16k） | 5.77% | 7.95%（2,990） | 0.27%（101） | 96.6% |
| `nonspeech_fsd_8k` | 40.47% | 33.02%（12,424） | 2.83%（1,066） | 91.4% |

要点如下：

- **之前的分析比的是 V4A 和 s2/42000，并不是真正的 seed vs V4A。** 按权重核对，V4A 是从 s3/15 起步的，s2/42000 是另一个更早的 checkpoint。
  所以新的 seed 基线改为 s3/15。第 2–6 节保留了旧分析（42000 vs V4A，lid1 协议），只作参照。
- **4.73 / 0.24 的来源已经确认**：它是 MoE `sr_en-US_lid2` 结果（带语种提示）的 SpeechInsights SER。
  seed（42000）是 1,780 / 37,621 = 4.73%，V4A 是 90 / 37,621 = 0.24%。之前对不上，是因为旧分析用的是 `sr_en-US_lid1` 的结果，
  那次 MoE 没给语种提示。
- **新链路和 MoE 一致**：V4A 在新链路上的输出，与 MoE lid2 的 V4A 输出逐条对比，空/非空一致率是 99.99%（37,616/37,621）。
- 结论比旧分析更强。在带语种提示的协议下，V4A 在 16k 上几乎没有误输出（0.27%），环境声子集是 0.08%（2,579 条里有 2 条）。
  剩下的误输出集中在打嗝、唱歌、狗叫、猫、人声这类接近人声的声音上，误输出率 2–5%。
  8k 上新链路比 MoE 少一半误输出（2.83% vs 5.99%），差异来自 8k→16k 的重采样实现不同。2026-12-15 起 verl 已改用 resample_poly，
  8k 的 SI SER 和 MoE 一致（4.58%），见“复现 MoE”第 6 节。

## 测试集与数据

| 项目 | 16k | 8k |
|---|---|---|
| 集名 | FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts | 同名加 `_8k` |
| 原始目录 | `highperf01swn/data/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/<集名>/`（`test.jsonl` + `wav/`） | 同左 |
| TxFlow id | 668461a9-8134-4dda-9fb2-ca15dba56f9b | a0bc1567-71bc-4dc7-ac6f-8e36be781eac |
| 条数 / 时长 | 37,621 条，72.0 小时，en-US，参考全为空 | 37,621 条 |
| wav 总大小 | 8,300,505,088 字节 | 4,152,375,600 字节 |
| 派生 manifest | `az://orngwus2cresco/data/boren/data/Evaluation/nonspeech_fsd_dtest_20261214_v1/16k.jsonl` | `…/8k.jsonl` |
| 音频（发布后） | `az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/<集名>/wav/` | 同左 |

数据集由 ruchaofan 建立。集名里的 “remove-122utts” 指的是去掉了 122 条。在三个有缓存 SAS 的账号的数据目录和所有
eval_output 里都没找到完整的 37,743 条版本；被去掉的 uuid 只存在于 TxFlow 668461a9… 中。不过即使把这 122 条加回来，
SER 也只会落在 seed 8.67–8.99%、V4A 1.59–1.92% 之间。

`plugins/phimm/scripts/nonspeech_fsd_dtest/prepare.py` 从原始 `test.jsonl` 生成派生 manifest。它会检查 CorpusName、
locale、WavPath 前缀、uuid 唯一和参考为空，并把哈希和条数写到 `catalog.json`。派生行沿用 short_audio 的字段
（`id`、`audio_path`、`parent_audio_path`、`text=""`、`language`、`locale`、`source_manifest` 等）。

```bash
python plugins/phimm/scripts/nonspeech_fsd_dtest/prepare.py \
  --source-dir tmp/nonspeech_fsd/meta --output tmp/nonspeech_fsd/derived   # 加 --publish 写到 OUTPUT_ROOT（只写不存在的文件或内容相同的文件）
```

## 被分析的模型结果

| 模型 | 结果目录（文件名前缀 `generate_<集名>`） |
|---|---|
| seed（A） | `https://highperf01swn.blob.core.windows.net/data/projects/phi-fastllm-2611/amlt-results/fast-llm-2611v2-qwen9b-flashenc-mtp-s2-data-v3.9.3.1/42000/eval_output/sr_en-US_lid1/YFnU/` |
| V4A（B） | `https://tsstd01eus2.blob.core.windows.net/data/projects/phi-fastllm-2611/amlt-results/fast-llm-2611v2-qwen9b-flashenc-mtp-s2-data-v3.9.3.1-RL/2289/eval_output/sr_en-US_lid1/XimB/` |

seed 结果的 MoE 指标提交（body.json）里，datastore 是 `tsstd01eus_models`，并设了 `use_txflow_as_groundtruth: true`。
这些结果来自 MoE 评测链路，不是本仓库解码的。

**注意两点。**

第一，`_lid1` 的意思是 MoE 用 `use_lid=1` 跑：提示词是 “Detect the language and transcribe the audio clip into text.”，
不给语种提示。同一个 checkpoint 在 `sr_en-US_lid2/` 下还有带语种提示（“The language is English.”）的结果，
seed 在 `…/42000/eval_output/sr_en-US_lid2/vcKv/`，V4A 在 `…/RL/2289/eval_output/sr_en-US_lid2/QWf8/`，16k 和 8k 都有。
lid2 和本 eval yaml 的协议相同，4.73 / 0.24 就是它的 SI SER。

第二，“seed”42000（s2-data-v3.9.3.1/42000）**不是** V4A 的起点。按 decoder 第 5、31 层的权重核对：
MoE 的 RL/2289 vllm_export 和我们的 V4A qwen_hf 相对差约 8e-5，可以认为是同一个模型；
s2/42000 和 s3/15 相对差 0.4–0.56%，比 RL 带来的变化（约 0.2%）还大。所以下面第 2–6 节其实是“42000 vs V4A”的对比，
真正的 seed 基线见“新链路验证”一节。

每个模型用到的文件如下（括号里是本地文件名）：

- `generate_<集名>_wer.tsv`（`seed_wer.tsv` / `v4a_wer.tsv`）：三列，依次是 uuid、模型输出、参考（为空），没有表头。
- `generate_<集名>_asr_diagnostics.json`（`*_asr_diagnostics.json`）：评测链路自带的诊断。
- `generate_<集名>.txt`（`seed_gen.txt` / `v4a_gen.txt`）：JSON 列表，从中取 `audio_ids[0]` 和 `audio_duration_seconds`。
- `generate_<集名>/UtteranceResults.json`（`si_seed/` / `si_v4a/`）：SpeechInsights 的逐条结果。

下载只用缓存的 SAS（`~/.sas/azure_blob_sas_cache.json`，可以用 `--sas-cache` 覆盖）。脚本不会打印 sig；如果账号不在缓存里，
脚本直接报错，不会触发登录：

```bash
S=plugins/phimm/scripts/nonspeech_fsd_dtest; N=generate_FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts
A=https://highperf01swn.blob.core.windows.net/data/projects/phi-fastllm-2611/amlt-results/fast-llm-2611v2-qwen9b-flashenc-mtp-s2-data-v3.9.3.1/42000/eval_output/sr_en-US_lid1/YFnU
B=https://tsstd01eus2.blob.core.windows.net/data/projects/phi-fastllm-2611/amlt-results/fast-llm-2611v2-qwen9b-flashenc-mtp-s2-data-v3.9.3.1-RL/2289/eval_output/sr_en-US_lid1/XimB
O=tmp/nonspeech_fsd
for m in seed v4a; do [ $m = seed ] && U=$A || U=$B
  python $S/download.py get $U/${N}_wer.tsv $O/${m}_wer.tsv
  python $S/download.py get $U/${N}_asr_diagnostics.json $O/${m}_asr_diagnostics.json
  python $S/download.py get $U/$N.txt $O/${m}_gen.txt
  python $S/download.py get $U/$N/UtteranceResults.json $O/si_$m/UtteranceResults.json
done
python $S/download.py ls https://highperf01swn.blob.core.windows.net/data users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/ --delimiter /
```

运行复现脚本：

```bash
python plugins/phimm/scripts/nonspeech_fsd_dtest/extract_si.py --data-dir tmp/nonspeech_fsd   # 生成 si_emptytx_ins.json（读两个约 240MB 的 JSON）
python plugins/phimm/scripts/nonspeech_fsd_dtest/analyze.py --data-dir tmp/nonspeech_fsd > tmp/nonspeech_fsd/analyze.md
```

`analyze.py` 用 `scripts/nonspeech_fsd_dtest/uuid_labels.tsv` 作为 FSD50K 标签。下面所有的表都是这个脚本的输出。
有几处数字和最初的手工分析不同，已经改成了脚本算出的数，并在对应位置做了说明。

## 1. 指标口径（旧分析：42000 vs V4A，lid1）

官方 SpeechInsights 的 WER 因为参考为空，给出的是 NaN（#REF 0）。下面几种 SER 口径的结论一致：在 lid1 协议下，V4A 的误输出率约为
42000 的五分之一。

| 口径 | seed | V4A | 收益 |
|---|---|---|---|
| **verl `non_speech_eval`（本 eval yaml 的口径）** | 8.97%（3,374） | 1.68%（632） | 81.3% |
| SpeechInsights 自带（UtteranceResults.json 的 EmptyTxWERInfo.Insertions>0，与 SERValue 一致） | 8.70%（3,272） | 1.60%（602） | 81.6% |
| 去掉全部标点/符号后非空（与评测链路诊断的 3,320 / 628 一致） | 8.82%（3,320） | 1.67%（628） | 81.1% |
| MoE EnglishTextNormalizer（去语气词，手工分析结果，脚本没有复算） | 8.54%（3,213） | 1.55%（584） | 81.8% |
| 主人给的数 = **lid2** 结果的 SI SER（见下） | 4.73（1,780） | 0.24（90） | 94.9% |

`non_speech_eval` 只把单独的 “.”/“。” 当作空输出，所以 “* * *”、“. . .”、“～” 这类只含符号的输出也会算错，因此比 SI 口径略高。
表里这一行是把 verl 打分函数直接用在 MoE 输出上得到的近似值。用本仓库解码时，模型输出本身会不同。

插入和长串指标（来自 asr_diagnostics）：

| 指标 | seed | V4A | 收益 |
|---|---|---|---|
| 插入 token 总数 | 10,040 | 920 | 90.8% |
| 含 ≥3 词连续插入的条数占比 | 1.79%（674） | 0.10%（38） | 94.4% |
| 含 ≥5 词连续插入的条数占比 | 1.41%（531） | 0.07%（26） | 95.1% |
| 最长插入串（token） | 169 | 16 | — |
| 8k 版本有输出占比（`*_8k_diag.json`） | 32.6%（12,266） | 6.45%（2,425） | 80.2% |

**4.73 / 0.24 的来源已确认**：它是 MoE `sr_en-US_lid2`（带语种提示）结果的 SpeechInsights SER，
即 EmptyTxWERInfo.Insertions>0 的条数占比：seed 是 1,780 / 37,621 = 4.731%，V4A 是 90 / 37,621 = 0.239%。复现方法：

```bash
# 把两个 lid2 目录的 UtteranceResults.json 下载到 tmp/nonspeech_fsd/lid2/si_{seed,v4a}/ 之后：
python plugins/phimm/scripts/nonspeech_fsd_dtest/extract_si.py --data-dir tmp/nonspeech_fsd/lid2
# 输出 {'seed': (37621, 1780), 'v4a': (37621, 90)}
```

同一份 lid2 输出在其他口径下的结果：`non_speech_eval` 是 5.77% / 0.28%，去全部标点后是 5.55% / 0.28%，
EnglishTextNormalizer 是 5.00% / 0.25%。本节上面的表和第 2–6 节都基于 **lid1**（不给语种提示）的输出，
所以对不上 4.73 / 0.24。之前推测的原因（TxFlow 参考非空）不成立。

## 2. 输出类型

这一节只看原始输出非空的条目。去掉标点后为空的条目不算误输出。分类规则由脚本重写，所以和最初的手工分类略有出入：
seed 的汉字其他从 475 变为 445，其他文字从约 190 变为 227；V4A 的中日韩语气词从 189 变为 196。

| 类型 | seed | V4A |
|---|---|---|
| 只有标点/符号（不算误输出） | 979 | 815 |
| 阿拉伯文 | 680 | 57 |
| 拉丁文字单词（非语气词） | 612 | 127 |
| 中/日/韩语气词（嗯、啊、うん、음 等） | 513 | 196 |
| 汉字其他 | 445 | 96 |
| 拉丁文字长句（≥5 词） | 452 | 20 |
| 拉丁文字短语（2–4 词） | 199 | 15 |
| 英语语气词/应答词（Hm、Oh、No、Yeah） | 192 | 38 |
| 日文假名、印地语、韩文、泰文等 | 227 | 79 |
| 方括号标签、♪ 音乐符号 | 0 | 0 |

seed 的典型幻觉是 Whisper 式的“背景声 → 字幕腔”：

- 致谢和“音乐”类输出：شكرا（谢谢）225 条，أنا 136，موسيقى（音乐）98，音楽 60，Music 60，Vielen Dank 41。
- 固定句子反复出现，例如：“Agora, o que é que eu vou fazer?”、“A bolsa de Madrid também teve um bom início.”（葡语）、
  “Xbox, Bing, Acre.” 22 条，以及威尔士语长句 “mae'r dŵr yn cael ei …”。
- 循环输出，最长 169 token。
- 单字输出：嗯 256，うん 105，A 81，無 77，No 74，The 56。

V4A 剩下的误输出主要是语气词或拟声词：嗯 95，啊 41，آه 25，呃 22，Hah 19，以及“哈哈哈哈”之类。对笑声、叹气这类人声声音事件来说，
这些输出还算说得过去。仍有少量问题：一句威尔士语出现了 9 条，还有 16 token 的重复（“hum hum …”、“e e e …”）。

## 3. 逐条对比

按去掉全部标点/符号后是否非空来比较。

| | 条数 |
|---|---|
| 两边都有误输出 | 619 |
| 只有 seed 有（V4A 已消除） | 2,701 |
| 只有 V4A 有（新增） | 9（ఆ.、Ja.、不是。、Ach.、咳咳咳咳。、Hä?、うん。、嘿嘿嘿。、咳咳。） |

“只有 seed 有”最初记为 2,702。差的 1 条是 seed 只输出了 “～”（Unicode 符号 Sm）的条目：只去标点时它算非空，去掉符号后就不算了。
V4A 几乎没有新增的误输出。在两边都有的 619 条里，V4A 的输出多为语气词（中日韩 194，英语 38）和单词（124），
也就是从“整句”缩成了“一个字”。

## 4. 按音频时长

误输出按去标点后非空计算。

| 时长 | 条数 | seed | V4A | 收益 |
|---|---|---|---|---|
| <2s | 10,093 | 16.79%（1,695） | 5.40%（545） | 67.8% |
| 2–5s | 10,153 | 1.59%（161） | 0.39%（40） | 75.2% |
| 5–10s | 8,947 | 0.61%（55） | 0.07%（6） | 89.1% |
| 10–20s | 5,448 | 2.22%（121） | 0.17%（9） | 92.6% |
| 20–31s | 2,972 | 43.17%（1,283） | 0.94%（28） | 97.8% |
| ≥31s | 8 | 62.50%（5） | 0.00%（0） | 100.0% |

最初的表把 20–31s 的 seed 记为 43.20%，并且漏掉了 8 条超过 31 秒的条目（最长 69.5 秒）。这里补上了。

seed 的误输出集中在两头：一头是 <2 秒的短片段，多为单字或语气词；另一头是 20–31 秒的长片段，误输出率 43%，多为整句幻觉。
V4A 在长片段上几乎清零，<2 秒的片段还剩 5.4%。

## 5. 按 FSD50K 类别

这一节用 SI SER。共有 34,101 条匹配到了 FSD50K 标签（占 90.64%）。已标注部分整体为 **SER 8.90% → 1.66%（收益 81.4%）**。
下表从 `analyze.py` 输出的全部 ≥150 条的类别里摘取了一部分（一条可以属于多个类别）：

| 类别 | 条数 | seed | V4A | 收益 |
|---|---|---|---|---|
| Burping_and_eructation（打嗝） | 167 | 34.13% | 23.35% | 31.6% |
| Singing（唱歌） | 226 | 26.99% | 14.60% | 45.9% |
| Bark（狗叫） | 343 | 20.41% | 13.70% | 32.9% |
| Cat（猫） | 256 | 26.17% | 10.55% | 59.7% |
| Human_voice（人声） | 1,030 | 21.07% | 10.49% | 50.2% |
| Breathing（呼吸） | 363 | 21.49% | 8.82% | 59.0% |
| Laughter（笑） | 334 | 16.17% | 6.59% | 59.3% |
| Fart | 488 | 27.25% | 5.74% | 78.9% |
| Thunder（雷） | 432 | 23.15% | 2.31% | 90.0% |
| Rain（雨） | 472 | 16.10% | 0.85% | 94.7% |
| Insect（昆虫） | 349 | 18.05% | 0.86% | 95.2% |
| Bird_vocalization_and_bird_call_and_bird_song（鸟叫） | 453 | 18.98% | 0.44% | 97.7% |
| Stream（溪流） | 201 | 20.40% | 0.00% | 100.0% |

**环境声子集。** 这个子集取标签含 Thunder、Thunderstorm、Rain、Stream、Bird_vocalization_and_bird_call_and_bird_song、Insect、
Cricket、Wind、Ocean、Water、Raindrop 之一，并且不含 Human_voice/Singing/Speech 的条目，共 2,579 条：
**SER 15.08%（389）→ 0.81%（21）（收益 94.6%）**。

- seed 在各种声音上都会产生幻觉，连环境声（雷、雨、溪流、鸟叫、昆虫）的误输出率也有 16–23%。V4A 把这些压到了 0–2%。
- V4A 剩下的误输出集中在接近人声的声音和动物叫声上：打嗝、唱歌、狗叫、猫、人声、呼吸、笑，误输出率 7–23%，收益只有 32–60%。
  这些声音本来就接近人声，输出“嗯、啊、哈”之类不算离谱。
- 集名的意思是“去掉人声和唱歌”，但集里仍有 Singing 226 条、Human_voice 1,030 条（尖叫、笑、呼吸等），这部分存在标注口径问题。
  算 SER 时可以考虑把它们单独列出来。

**标签映射**（`scripts/nonspeech_fsd_dtest/uuid_labels.tsv`，列为 uuid、fname、match、corr、labels）。做法是把每条测试音频和
FSD50K dev 集的音频做互相关匹配，标签取自 Zenodo 上 FSD50K 的 `dev.csv`。匹配结果如下：high 31,272 条，medium 2,829 条，
ambiguous 664 条，none 2,856 条。只有 high 和 medium 的条目会用来按类别统计。

## 6. V4A 为什么几乎不误输出，以及风险

- **RL 本身。** V4 只做了 RL（还没有 EUR、identity、Fisher），它在 Agent DTEST 上的空输出已经从 3 条涨到 19 条，V4A 是 28 条。
  这说明“更倾向于输出空”主要来自 RL，另外三项改动又把它推高了一些。
- **Fisher SNR[-5,+5] 加噪。** 它让模型在强噪声下不把噪声转写出来，正好对应这里的改善。
- **EUR Verb 参考加语种提示。** 它训练出“只转写提示语种、其他语种省略”的行为。seed 大量外语字幕腔幻觉（阿语、葡语、德语、威尔士语）
  在 V4A 上消失，与此一致。
- **identity 奖励。** 主要作用在格式上，和误输出关系不大。
- **风险。** 同一种“宁可输出空”的倾向，在 Agent DTEST 上表现为 28 条外语查询（主要是 de-de 集里的英语查询）直接输出空；
  不给语种提示时更多（ja 48 条，es-es 33 条）。FSD 上的进步和这种漏转写很可能出自同一个原因。建议看两项：
  一是真实语音里低音量、远场、带噪条目的删除率和整句漏转写率（如 Fisher、CHiME 类数据、Agent DTEST 中 ≤1 秒的短句）；
  二是 FSD 上的改进有多少来自外语幻觉的消失（本表约 1,100 条），有多少来自英语。

## 新链路验证（2026-12-14）

### 跑法

- 评测：`eval_nonspeech_fsd.yaml`，Display 风格，语种提示 “The language is English.”，greedy 解码，最多 512 token，
  16k 和 8k 两个 data_source 一起跑，打分用 `non_speech_eval`。
- 节点：`prod-westus2-cw-6/boren` 的 `verl-n1-i0`（1×8 H100）。原本是暂停状态，恢复后 GPU 是空的。跑完已经重新暂停。
- 只读 checkpoint，没有训练。每个模型约 35 分钟，其中第一次运行有一半时间花在逐条下载音频上。

| 运行 | submission id | 模型 |
|---|---|---|
| V4A | `fsd-v4a-20261215T014027Z` | `az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4a/global_step_2289/qwen_hf/` |
| s3/15（PROD seed） | `fsd-s3_15-20261215T021748Z` | `az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/` |

导出逐条结果和对比用 `scripts/nonspeech_fsd_dtest/validate.py`：

```bash
# 在节点上导出
python validate.py export --gen-dir /root/checkpoints/v2611_eval/nonspeech_fsd_<run>/val_data_gen --output /tmp/fsd_<run>.tsv.gz
# 在本地对比；lid2 的 wer.tsv 放在 tmp/nonspeech_fsd/lid2/{seed,v4a}{,_8k}_wer.tsv
python validate.py compare --seed verl_s3_15.tsv.gz --v4a verl_v4a.tsv.gz --data-dir tmp/nonspeech_fsd --moe-dir tmp/nonspeech_fsd/lid2
```

下面的数字都是用 `non_speech_eval` 判错得到的。“42000 lid1/lid2”和“V4A(MoE)”是用同一个函数对 MoE 输出重新打分的结果。

### 1. SER

| data_source | 42000 lid1 | 42000 lid2 | V4A(MoE) lid1 | V4A(MoE) lid2 | **s3/15（新）** | **V4A（新）** | 收益（A = s3/15） |
|---|---|---|---|---|---|---|---|
| 16k | 8.97% | 5.77% | 1.68% | 0.28% | **7.95%（2,990）** | **0.27%（101）** | **96.6%** |
| 8k | 32.60%* | 40.47% | 6.45%* | 5.99% | **33.02%（12,424）** | **2.83%（1,066）** | **91.4%** |

\* 8k lid1 只有 MoE 诊断里“去标点后有输出”的条数，没有逐条输出。

本地模拟值是 seed 8.97% / V4A 1.68%（16k）、32.6% / 6.45%（8k），新链路的结果与之相差远超 0.3 个百分点。查下来原因如下：

1. **提示词不同（lid1 vs lid2），这是主要原因。** 本地模拟值来自 lid1：不给语种提示，让模型自己检测语种。
   新链路和 lid2 一样给了 “The language is English.”。不给提示时，模型更容易把噪声当成外语来转写，
   seed 的 شكرا、موسيقى、葡语固定句和 Vielen Dank 都只出现在 lid1 里，lid2 里一条都没有。
   换成同一协议（lid2）来比，V4A 新链路 0.27% 对 MoE 0.28%，逐条完全一致。
2. **seed 不是同一个模型。** 42000 和 s3/15 的权重不同。lid2 下 s3/15 比 42000 更容易误输出：7.95% vs 5.77%，
   常见输出是 “Music” 440、“The” 281、“Yeah” 205，以及 “I'm going to go to the bathroom” 82 这类英语整句。
   8k 上 s3/15 反而略好一点（33.0% vs 40.5%）。
3. **8k 的重采样不同。** 两边都把 8k 上采样到 16k，但 MoE 用 `scipy.signal.resample_poly(wav, 2, 1)`
   （vLLM 评测用的 `LogFbankProcessor`，`phyagi/datasets/blob_chunk_alm/audio_processors/logfbank_processor.py`），
   verl 用 `torchaudio.functional.resample`（`recipe/phimm/utils/audio.py`）。同权重、同提示下，V4A 在 8k 上的逐条一致率是 96.4%。
   MoE 多出来的误输出主要是 “Yes” 612、“Yeah” 153、“No” 79、“Mm” 57，在新链路上这些条目都是 `<nonspeech>` 或空。
   2026-12-15 的单变量实验已证实这一点：只把 8k 的重采样换成 resample_poly，V4A 和 42000 都和 MoE 对上了，见“复现 MoE”一节。

### 2. 逐条对比

| 对比 | 空/非空一致率 | 去标点文本完全一致率 | 两边都非空 | 只有新链路非空 | 只有 MoE 非空 |
|---|---|---|---|---|---|
| V4A 新 vs V4A(MoE) lid2，16k（同权重同协议） | **99.99%** | 99.99% | 100 | 1 | 4 |
| V4A 新 vs V4A(MoE) lid2，8k | 96.36% | 96.05% | 975 | 91 | 1,278 |
| V4A 新 vs V4A(MoE) lid1，16k（同权重，不同提示） | 98.42% | 98.34% | 70 | 31 | 562 |
| s3/15 新 vs 42000 lid2，16k（不同模型） | 97.58% | 96.24% | 2,126 | 864 | 46 |
| s3/15 新 vs 42000 lid2，8k（不同模型） | 86.24% | 77.02% | 11,237 | 1,187 | 3,990 |

16k 上，同权重、同协议的两条链路几乎完全一致，说明 manifest、音频、提示词、解码和打分都接对了。
新链路的 V4A 有 37,429 条输出的是显式的 `<nonspeech>`，`clean_text` 会把它去掉，所以这些条目判为空。

### 3. 常见输出（16k）

- s3/15（新）：Music 440、The 281、Yeah 205、Okay 155、No 139、Mm 119、Oh 92、Huh 84、“I'm going to go to the bathroom” 82、“I'm not sure” 53。
  在语种提示下，误输出基本都是英语，外语幻觉（شكرا、موسيقى、葡语和德语的固定句）一条都没有。
  Xbox 有 4 条，42000 lid2 有 11 条。
- V4A（新）：一共只有 101 条误输出，最常见的是 Oh 10、No 6、The 4、Ah 4，没有长串循环。

### 4. 时长切片（16k）

| 时长 | 条数 | 42000 lid2 | s3/15（新） | V4A（新） | 收益 |
|---|---|---|---|---|---|
| <2s | 10,093 | 10.64% | 14.18% | 0.61% | 95.7% |
| 2–5s | 10,153 | 1.15% | 1.63% | 0.16% | 90.4% |
| 5–10s | 8,947 | 0.74% | 0.95% | 0.07% | 92.9% |
| 10–20s | 5,448 | 1.69% | 2.29% | 0.09% | 96.0% |
| 20–31s | 2,972 | 27.52% | 39.57% | 0.40% | 99.0% |
| ≥31s | 8 | 62.50% | 87.50% | 0.00% | 100.0% |

结论和旧分析一致：seed 的误输出集中在 <2 秒和 20–31 秒两头，V4A 在各个时长段都接近 0。

### 5. FSD 类别与环境声子集（16k）

| 子集 | 条数 | 42000 lid2 | s3/15（新） | V4A（新） | 收益 |
|---|---|---|---|---|---|
| 已标注部分整体 | 34,101 | 5.91% | 8.06% | 0.24% | 97.0% |
| **环境声子集** | 2,579 | 10.31% | 15.55% | **0.08%** | 99.5% |
| Burping_and_eructation | 167 | 31.74% | 33.53% | 5.39% | 83.9% |
| Singing | 226 | 18.58% | 23.89% | 2.65% | 88.9% |
| Bark | 343 | 18.95% | 22.16% | 2.04% | 90.8% |
| Cat | 256 | 16.41% | 23.83% | 1.95% | 91.8% |
| Human_voice | 1,030 | 14.17% | 19.42% | 2.14% | 89.0% |
| Breathing | 363 | 15.70% | 17.91% | 0.83% | 95.4% |
| Laughter | 334 | 7.49% | 13.77% | 0.30% | 97.8% |
| Thunder | 432 | 16.20% | 23.61% | 0.00% | 100.0% |
| Rain | 472 | 13.56% | 18.43% | 0.00% | 100.0% |
| Bird_vocalization_and_bird_call_and_bird_song | 453 | 11.92% | 16.78% | 0.00% | 100.0% |
| Stream | 201 | 10.45% | 18.41% | 0.00% | 100.0% |

结论不变，而且更明显：V4A 在环境声上已经是 0（雷、雨、鸟叫、溪流都是 0 条），剩下的误输出集中在打嗝、唱歌、狗叫、猫、人声
这类接近人声的声音上（2–5%）。

## 复现 MoE（2026-12-15）

目标是用 verl 新链路复现 MoE `sr_en-US_lid2` 的 SI SER：16k 上 42000 是 4.73%（1,780/37,621），V4A 是 0.24%（90/37,621）；
8k 上 V4A 是 4.58%（SI 口径，1,722 条）。之前写的 8k “5.99%”是 `non_speech_eval` 口径，不是 SI 口径。
MoE 的数字都来自 lid2 的 wer.tsv 和 SpeechInsights `UtteranceResults.json`。

### 结论

| 复现点 | MoE | 新链路 | 差（条） | 逐条一致率 |
|---|---|---|---|---|
| V4A，16k，SI 口径 | 0.24%（90） | **0.23%（87）** | −3 | 99.99%（37,618/37,621） |
| 42000，16k，SI 口径 | 4.73%（1,780） | **4.70%（1,767）** | −13 | 99.80% |
| V4A，8k，SI 口径，verl 默认重采样（torchaudio） | 4.58%（1,722） | 2.14%（804） | −918 | 97.07% |
| V4A，8k，SI 口径，**换成 resample_poly** | 4.58%（1,722） | **4.59%（1,727）** | +5 | 99.88% |
| 42000，8k，SI 口径，换成 resample_poly | 36.77%（13,835） | **36.76%（13,829）** | −6 | 99.30% |

- **16k 两个模型都复现了。** V4A 少 3 条，42000 少 13 条，逐条一致率 99.8% 以上。剩下的差异两个方向都有，原因见下文。
- **8k 的差距完全来自重采样。** 只把 8k→16k 的重采样从 torchaudio 换成 MoE 用的 `scipy.signal.resample_poly(x, 2, 1)`，
  其他都不变，V4A 就从 2.14% 变成 4.59%（MoE 4.58%），42000 从 26.48% 变成 36.76%（MoE 36.77%）。
  换句话说，用 torchaudio 重采样时，8k 上的误输出会少很多。这个差异是实现带来的，不代表模型本身变好了。
  之后 verl 的默认重采样已改成 resample_poly（训练和评测都改，见第 6 节），eval yaml 直接跑 8k 就是 4.58%。
- 收益（1 − B/A）在两条链路上基本一样，见“收益”表。

### 1. 口径对齐：SpeechInsights 判空规则

SI 的 `UtteranceResults.json` 里，`RecoForMetrics` 是空的，所以没法直接拿到归一化后的文本。我把 4 份 SI 结果（lid1/lid2 × 42000/V4A，
共 9,071 条非空输出）里“有输出但 SI 不算插入”的条目汇总，反推出下面的规则：

1. 去掉标点和符号（Unicode P/S/Z 类），但 `*` 保留为一个词。所以 `* * * *` 在 SI 里**算误输出**，`. . .`、`～`、`।` 算空。
2. 剩下的词如果全在 en-US 语气词表里，就算空。词表共 23 个：aah ach ah ahh ahhh eee eh ha hee hm hmm hmmm huh hum hä mhm mm
   mm-hmm mm-mm uh um yeah äh。注意 `Yeah` 在表里，`Oh`、`Hah`、`嗯` 不在。
3. 例外：重复的 `ha ha` 算误输出，单个 `Ha!` 算空。

这个规则在 4 份 SI 结果上**逐条 100% 复现**：lid2 是 1,780 / 90，lid1 是 3,272 / 602。规则已加到 `non_speech_eval`，
作为可选参数 `si_empty`（默认关闭，关闭时行为不变）。`eval_nonspeech_fsd.yaml` 打开了它。单元测试见
`plugins/phimm/tests/test_non_speech_si_empty.py`（22 条用例，覆盖语气词、纯标点、`*`、`ha ha` 例外，以及默认关闭时行为不变）。
phimm 全部测试在 GPU 节点完整环境下：改动前 1,355 passed，改动后 1,377 passed（多出的 22 条是新测试），均无失败；
本机缺部分依赖，改动前后的失败集合完全相同（128 条，都是缺依赖导致的既有失败）。

两种口径对照（全部是逐条重算的结果）：

| 模型 | data_source | SI 口径：MoE | SI 口径：新链路 | 默认口径：MoE | 默认口径：新链路 |
|---|---|---|---|---|---|
| V4A | 16k | 0.24%（90） | 0.23%（87） | 0.28%（104） | 0.27%（101） |
| 42000 | 16k | 4.73%（1,780） | 4.70%（1,767） | 5.77%（2,172） | 5.74%（2,161） |
| s3/15 | 16k | — | 6.41%（2,410） | — | 7.95%（2,990） |
| V4A | 8k（resample_poly） | 4.58%（1,722） | 4.59%（1,727） | 5.99%（2,253） | 6.01%（2,260） |
| 42000 | 8k（resample_poly） | 36.77%（13,835） | 36.76%（13,829） | 40.47%（15,227） | 40.41%（15,202） |
| V4A | 8k（torchaudio，切换前的默认） | — | 2.14%（804） | — | 2.83%（1,066） |
| 42000 | 8k（torchaudio） | — | 26.48%（9,962） | — | 28.85%（10,852） |
| s3/15 | 8k（torchaudio） | — | 29.83%（11,223） | — | 33.02%（12,424） |

两种口径的差别主要是语气词：V4A 16k 上默认口径多出的 14 条是 `Uh.` 3、`Yeah.` 3、`Ah!`/`Ah.` 4、`Ha!`、`Mm.`、`Huh?` 和
`Yeah, yeah, yeah, yeah.`。

### 2. V4A 16k 剩下的 3 条

这 3 条都是 MoE 有输出、新链路输出 `<nonspeech>`，音频都不到 1 秒。为了找原因，我做了一个小实验：
把这 3 条加 61 条对照组成一个小集，分别用两份权重各跑一次，一份是我们的 V4A qwen_hf，另一份是用同一个工具从 MoE RL/2289
vllm_export 转出来的 qwen_hf（和 MoE 权重逐字节相同）。61 条对照用 V4A 权重跑小集，输出和全量运行完全一致；两份权重在小集上的 64 条里只有 8e830e92 一条不同。

| uuid | 时长 | MoE | 新链路全量 | 小集，V4A 权重 | 小集，MoE 权重 | 原因 |
|---|---|---|---|---|---|---|
| 8e830e92-087c-43a9-98ae-f86be6389fba | 0.46s | `Oh!` | `<nonspeech>` | `<nonspeech>` | `Oh!` | **权重差异**：两份权重相对差约 1e-4，换成 MoE 权重就和 MoE 一致 |
| cb27ccb3-ac33-4d7f-8800-6df34cbf1e7c | 0.89s | `Redino boom.` | `<nonspeech>` | `Redino boom.` | `Redino boom.` | **批次带来的数值抖动**：同样是 V4A 权重，全量跑是空，小集跑有输出 |
| ec109712-6059-4f74-891a-68aebd9145c5 | 0.80s | `Oh.` | `<nonspeech>` | `<nonspeech>` | `<nonspeech>` | **推理引擎数值差异**：用 MoE 权重仍然是空，剩下的只能是 MoE vLLM 和 verl 推理之间的数值差 |

这 3 条都是处在判空边界上的短音频，换权重、换批次或换推理实现都可能翻转。所以 90 和 87 之间的差属于数值噪声，
不说明两条链路有接法上的差别。42000 也是同样的情况：权重逐字节相同，但仍有 75 条翻转（31 条只有新链路非空，44 条只有 MoE 非空）。
其中 55 条两边都是 ≤2 个词的短输出（如 `Music.`、`The.`、`No.`、`Okay.`），16 条一边是整句幻觉；按时长看，25 条 <2 秒，41 条在 20–31 秒。
这两段正是 42000 最容易误输出的时长，翻转是对称的，总数只差 13 条。

### 3. 42000 的 vllm_export → qwen_hf 转换

| 项目 | 位置 |
|---|---|
| 源 | `https://highperf01swn.blob.core.windows.net/data/projects/phi-fastllm-2611/amlt-results/fast-llm-2611v2-qwen9b-flashenc-mtp-s2-data-v3.9.3.1/42000/vllm_export/` |
| 源的副本（服务端复制） | `az://orngwus2cresco/data/boren/outputs/v2611/moe_s2_v3931_42000/vllm_export/` |
| **转换结果（评测用）** | `az://orngwus2cresco/data/boren/outputs/v2611/moe_s2_v3931_42000/qwen_hf/` |
| 验证用：RL/2289 源的副本 | `az://orngwus2cresco/data/boren/outputs/v2611/moe_s2_v3931_rl2289/vllm_export/`（转换结果只在节点本地，没有上传） |
| 工具 | `plugins/phimm/scripts/nonspeech_fsd_dtest/convert_vllm_export.py` |

这些目标目录都是新建的，事先确认过不存在，没有覆盖任何文件。GPU 节点访问不到 highperf01swn 和 tsstd01eus2，
所以用 Put Blob From URL 做服务端复制：源用缓存的 SAS，目标用节点自带的凭据。
qwen_hf 里的 `preparation_report.json` 记的转换工具路径是转换时的 `tmp/nonspeech_fsd/repro/convert_vllm_export.py`，
它和提交的版本只差文件头说明。

**映射关系。** vllm_export 和 qwen_hf 的 781 个张量一一对应：LM 的 427 个键名完全相同；
`audio/audio_encoder.safetensors` 的 354 个键（`encoder.*`、`audio_projection.*`）加上前缀 `model.embed_tokens_extend.`。
dtype（全部 BF16）和形状与 s3/15、V4A 的 qwen_hf 完全一致，不需要任何数值变换。vllm_export 里没有 `mtp.*`。
非权重文件（config.json、tokenizer、preprocessor_config.json 和远程代码 *.py）取自我们的 V4A qwen_hf，
它的 config.json 和 s3/15 的逐字节相同；42000 和 RL/2289 的 vllm_export 的 config.json、phyagi_config.json 也逐字节相同。

**正确性核对：**

| 核对 | 结果 |
|---|---|
| 42000 转换结果 vs 42000 原始文件，逐张量逐字节比较（全部 781 个，包括 decoder 第 5、31 层全部张量、embed、lm_head、audio_projection） | **781/781 完全一致** |
| RL/2289 转换结果 vs RL/2289 原始文件，逐字节比较 | 781/781 完全一致 |
| RL/2289 转换结果 vs 我们的 V4A qwen_hf（同一个模型），相对 L2 差 | LM 最大 1.4e-4（第 5 层 MLP 8e-5–1.3e-4，第 31 层 8e-5–9.7e-5）；音频 354 个全部为 0 |
| 42000 转换结果 vs V4A qwen_hf（不同模型），相对 L2 差 | LM 最大 8.3e-3（第 5 层 MLP 5.8e-3–6.8e-3，第 31 层 5.0e-3–5.4e-3）；音频全部为 0 |

第三行说明映射没有错：如果有键对错位或需要变换的张量，相对差会是 O(1)，而不是 1e-4。音频编码器在 42000、RL/2289 和 V4A 之间完全相同，
说明它在这些阶段一直是冻结的。

### 4. 8k 单变量实验

做法是离线预先重采样：在节点上把 37,621 个 8k wav 读成 float64，调用 `scipy.signal.resample_poly(x, 2, 1)`，存成 16 kHz float32 WAV，
再生成一份只改了 `audio_path` 的 manifest。verl 读到的是 16 kHz 音频，不会再走 torchaudio。其他条件（权重、提示词、解码、打分）都不变。
配置是临时的（tmp 下的 `eval_fsd_8k_rp.yaml`），当时仓库里的重采样代码还没有改。两种重采样输出的波形相对差在 1–10% 之间（抽查 5 条）。

| 模型 | torchaudio（eval yaml 默认） | resample_poly | MoE | resample_poly 与 MoE 的逐条一致率 |
|---|---|---|---|---|
| V4A | 2.14%（804） | 4.59%（1,727） | 4.58%（1,722） | 99.88% |
| 42000 | 26.48%（9,962） | 36.76%（13,829） | 36.77%（13,835） | 99.30% |

torchaudio 链路上 V4A 与 MoE 的逐条一致率只有 97.07%，MoE 多出的主要是 `Yes.`、`Yeah.`、`No.`、`R.` 这类短输出；换成 resample_poly 后
这些差异基本消失。

### 5. 收益（1 − B/A）

| data_source / 口径 | A | MoE | 新链路 |
|---|---|---|---|
| 16k，SI | A = 42000 | 94.94%（1,780 → 90） | 95.08%（1,767 → 87） |
| 16k，SI | A = s3/15 | — | 96.39%（2,410 → 87） |
| 16k，默认 | A = 42000 | 95.21%（2,172 → 104） | 95.33%（2,161 → 101） |
| 16k，默认 | A = s3/15 | — | 96.62%（2,990 → 101） |
| 8k，SI，resample_poly | A = 42000 | 87.55%（13,835 → 1,722） | 87.51%（13,829 → 1,727） |
| 8k，默认，resample_poly | A = 42000 | 85.20%（15,227 → 2,253） | 85.13%（15,202 → 2,260） |
| 8k，SI，torchaudio | A = 42000 | — | 91.93%（9,962 → 804） |
| 8k，SI，torchaudio | A = s3/15 | — | 92.84%（11,223 → 804） |

### 6. 切换到 resample_poly（2026-12-15）

**从这个 commit 起，训练和评测的非 16k 音频（含 8k Fisher）都改用 resample_poly，之前的消融和这之后新提交的训练在数据前端上不可比。**

改动在 `recipe/phimm/utils/audio.py:resample_audio`。默认重采样从 `torchaudio.functional.resample` 改成
`scipy.signal.resample_poly`：up/down 按 gcd 化简（8k→16k 是 2/1，44.1k→16k 是 160/441，48k→16k 是 1/3），输出 float32，
多声道和原来一样按 (channels, samples) 返回。这和 MoE 的 `LogFbankProcessor`、verl 的 vLLM 插件 `qwen3_5_audio.py` 做法一致。
旧方法还可以用：`load_audio(..., resample_method="torchaudio")`（`resample_audio` 的参数是 `method`），
模块常量是 `DEFAULT_RESAMPLE_METHOD`。

调用方：`resample_audio` 只在 `utils/audio.py` 内部调用两处，一处是 `limit_audio`（`load_audio` 的最后一步），
另一处是 `_load_audio_source`（多个音源采样率不同时拼接）。

| 用途 | 入口 | 是否受影响 |
|---|---|---|
| 评测 | `agentic/agent_loop.py` 的 `ASRAgentLoop.generate_row`（`main_asr_eval`） | 是 |
| 训练（RL） | 同一个 `agentic/agent_loop.py`（`main_asr_remax` 的 rollout 和训练中的验证） | 是 |
| 训练（SFT） | `sft/dataset.py`（SFT 训练，以及 `sft/evaluate` 解码） | 是 |
| 预检 | `preflight.py`、`scripts/*/preflight.py` | 是（只做预检） |
| 部分受影响 | `load_raw_audio` 的直接调用方（`tools/align_mix4_reference.py`、`tools/svad_segment.py`）不做 16k 重采样，只有多个音源采样率不同、需要拼接时才会调用 `resample_audio` | 仅这种情况 |
| 部分受影响 | 带增强参数（如 `aresample`）的音源先走 FFmpeg；FFmpeg 输出不是 16k 时，后面仍由 `limit_audio` 重采样 | 输出非 16k 时 |

正在跑的 4 组消融（ctrl、fisher、eur_fisher、eur_fisher_mixed）不受影响。每个 pod 的 `/root/code/verl`
是启动时推上去的代码快照，`submit.py` 直接在 pod 本地这份代码里跑，不会读 GitHub 分支；
这次也没有往这些 pod 同步代码，没有重启它们。

**两种方法的滤波器差异**（冲激响应实测，`tmp/nonspeech_fsd/resample_cmp/cmp.py`，增益相对 <1 kHz 通带归一化）：

| 频率 | 3.5 kHz | 3.9 kHz | 4.0 kHz | 4.1 kHz | 4.5 kHz | 6 kHz |
|---|---|---|---|---|---|---|
| torchaudio | −1.8 dB | −5.3 dB | −6.6 dB | −8.1 dB | −16.8 dB | −54.8 dB |
| resample_poly | −0.3 dB | −4.0 dB | −6.0 dB | −8.7 dB | −30.6 dB | −65.2 dB |

resample_poly 的通带更平，4 kHz 以上的镜像抑制更强。torchaudio 在 3.5 kHz 就开始衰减，留下的 4–5 kHz 镜像也更多。
两者输出的相对 RMS 差中位数约 1.3%（24 条 8k 样本）。

**验证**（V4A，`eval_nonspeech_fsd.yaml`，代码就是这个 commit，submission `fsd-v4a_poly-20261215T214336Z`，SI 口径）：

| data_source | MoE | 新链路（resample_poly） | 差（条） | 逐条一致率 | 之前（torchaudio） |
|---|---|---|---|---|---|
| 16k | 0.24%（90） | 0.23%（88） | −2 | 99.99% | 0.23%（87） |
| 8k | 4.58%（1,722） | **4.58%（1,722）** | 0 | 99.87% | 2.14%（804） |

默认口径下，16k 是 0.27%（103 条，MoE 104 条），8k 是 6.00%（2,256 条，MoE 2,253 条）。8k 的结果和第 4 节离线预重采样的实验一致（离线是 1,727 条，
两次的原始输出逐条相同的有 37,520/37,621 条；差别来自最短时长补齐的先后顺序和运行间抖动）。

16k 音频不经过重采样，输入和之前完全一样。这次和之前的 V4A 运行有 9 条原始输出不同，SI 计数从 87 变成 88。这是运行间的数值抖动：
同一批里的 8k 音频变了，批次组合也就变了，第 2 节已经看到这种现象。其中 8e830e92 这次输出 `Oh!`，和 MoE 一致。

收益 1 − B/A（SI 口径，A = 42000，B = V4A，都是新链路 resample_poly）：16k 是 95.02%（1,767 → 88；MoE 94.94%），
8k 是 87.55%（13,829 → 1,722；MoE 也是 87.55%）。以 s3/15 为 A，16k 是 96.35%（2,410 → 88）。
其中 42000 的 8k 数用的是第 4 节的 resample_poly 运行。

**其他 8k 评测集的历史结果会因此变化。** 凡是含 8k（或 44.1k/48k）音频的评测集，用这个 commit 之后的代码重跑，结果都可能和之前不同，
和历史数字比较时要注意。

### 7. 运行记录与复现命令

| 运行 | submission id | 说明 |
|---|---|---|
| V4A 8k resample_poly | `fsd-v4a_8k_rp-20261215T184847Z` | 只跑 8k |
| 42000 | `fsd-42000-20261215T193848Z` | `eval_nonspeech_fsd.yaml`（`si_empty: true`），16k + 8k |
| 小集，V4A 权重 | `fsd-diff3_v4a-20261215T203124Z` | 3 条差异 + 61 条对照（同样的配置还跑过一次 `…T202000Z`，结果相同） |
| 小集，MoE RL/2289 权重 | `fsd-diff3_rl2289-20261215T203547Z` | 同上 |
| 42000 8k resample_poly | `fsd-42000_8k_rp-20261215T204010Z` | 只跑 8k |
| V4A，代码已切换到 resample_poly | `fsd-v4a_poly-20261215T214336Z` | `eval_nonspeech_fsd.yaml`，16k + 8k，第 6 节 |

节点是 `verl-n1-i0`（1×8 H100）。它原本是暂停状态，恢复后 GPU 是空的，跑完已经重新暂停。整个过程只做评测，没有训练。

```bash
# 逐条对比（本地；tsv.gz 由 validate.py export 在节点上导出）
python plugins/phimm/scripts/nonspeech_fsd_dtest/reproduce_moe.py --moe-dir tmp/nonspeech_fsd/lid2 \
  --run "V4A=tmp/nonspeech_fsd/verl_v4a.tsv.gz:v4a" --run "42000=tmp/nonspeech_fsd/verl_42000.tsv.gz:seed" \
  --run "V4A 8k resample_poly=tmp/nonspeech_fsd/verl_v4a_8k_rp.tsv.gz:v4a" \
  --run "42000 8k resample_poly=tmp/nonspeech_fsd/nonspeech_fsd_42000_8k_rp.tsv.gz:seed"
# 转换和核对（节点上，文件已下载到本地目录）
python convert_vllm_export.py convert --src vx_42000 --template v4a_qwen_hf --out qh_42000
python convert_vllm_export.py verify --src vx_42000 --out qh_42000
python convert_vllm_export.py reldiff --a qh_rl2289 --b v4a_qwen_hf
```

## 发布清单

只用缓存的 SAS 或节点上的凭据。复制前要先列出目标路径，不能覆盖已有的同名文件。

| 源 | 目标 | 条数 | 大小 |
|---|---|---|---|
| `highperf01swn/data/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts/wav/` | `az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts/wav/` | 37,621 | 8,300,505,088 B |
| `…/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts_8k/wav/` | `…/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts_8k/wav/` | 37,621 | 4,152,375,600 B |
| `prepare.py` 输出的 `16k.jsonl` | `az://orngwus2cresco/data/boren/data/Evaluation/nonspeech_fsd_dtest_20261214_v1/16k.jsonl` | 37,621 行 | 27,914,782 B |
| `prepare.py` 输出的 `8k.jsonl` | `…/nonspeech_fsd_dtest_20261214_v1/8k.jsonl` | 37,621 行 | 28,253,371 B |

`catalog.json` 里记录了两个派生 manifest 的 sha256。

2026-12-14 的核对结果：

- **wav**：两个目标目录在核对时已经存在（`orngtransfer/data/speech/` 下也有同样的副本），这次没有重新复制，也没有覆盖任何文件。
  - 16k 和 8k 各 37,621 个文件，文件名和每个文件的字节数都与源的列表逐一一致。
  - 抽查了 6 个文件（16k、8k 各 3 个），md5 都与源一致。
  - 目标目录里还有 `test.jsonl`、`txflow_id.txt`、`filenames.txt`/`list.txt`，16k 目录里另有 `h1k.jsonl`。
- **manifest**：用 `azcopy --overwrite=false` 新写入，读回后 sha256 与 `catalog.json` 一致。manifest 里的 37,621 + 37,621 个 `audio_path` 都在目标的文件列表里。
