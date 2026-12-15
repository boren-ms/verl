# 非语音测试集 FSD DTEST：评测接入与 seed vs V4A 误输出分析

`nonspeech_fsd.yaml` 是 FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts 的 16k 和 8k 两个版本，
对应两个 data_source：`nonspeech_fsd`、`nonspeech_fsd_8k`。评测入口是
`v2611_dev/eval/eval_nonspeech_fsd.yaml`。这个测试集的参考全部为空，因此指标是 SER：
只要模型有输出，这一条就算 1 个错。打分直接用现有的
`recipe/phimm/reward/asr_eval.py:non_speech_eval`（每条 `n_err` = 清理后输出非空，`n_ref` = 1），
语料级 `p_err` 就是 SER，打分代码没有改。

> **数据发布状态（commit 时）**：派生 manifest 和 wav 还没有发布到 orngwus2cresco。发布之前，这份 eval yaml 跑不起来。
> 需要发布的文件见文末“发布清单”。

全文的收益都按 1 - B/A 计算（A = seed，B = V4A）。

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

## 1. 指标口径

官方 SpeechInsights 的 WER 因为参考为空，给出的是 NaN（#REF 0）。下面几种 SER 口径的结论一致：V4A 的误输出率约为
seed 的五分之一。

| 口径 | seed | V4A | 收益 |
|---|---|---|---|
| **verl `non_speech_eval`（本 eval yaml 的口径）** | 8.97%（3,374） | 1.68%（632） | 81.3% |
| SpeechInsights 自带（UtteranceResults.json 的 EmptyTxWERInfo.Insertions>0，与 SERValue 一致） | 8.70%（3,272） | 1.60%（602） | 81.6% |
| 去掉全部标点/符号后非空（与评测链路诊断的 3,320 / 628 一致） | 8.82%（3,320） | 1.67%（628） | 81.1% |
| MoE EnglishTextNormalizer（去语气词，手工分析结果，脚本没有复算） | 8.54%（3,213） | 1.55%（584） | 81.8% |
| 主人给的数（**来源未确认**） | 4.73 | 0.24 | 94.9% |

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

**4.73 / 0.24 的来源未确认。** 这两个数在两份结果文件和诊断里都无法精确复现。试过的口径包括：去语气词、只算拉丁文字、
按小时、按词数，以及“插入词数 ≥k 才算错”。按比例看最接近的是“长串插入”：≥5 词时 seed/V4A 的比值是 20.4，主人数字的比值是 19.7。
推测原因：body.json 设了 `use_txflow_as_groundtruth: true`，结果提交到 siv2 指标服务（MoE 看板），用的是 TxFlow 上的参考，
不是本地 TSV 里的空参考。如果 TxFlow 参考里有部分条目不为空（或者带标签），SER 的分子就会和本地算的不同，而本地文件复现不了这一点。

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

## 发布清单

只用缓存的 SAS 或节点上的凭据。复制前要先列出目标路径，不能覆盖已有的同名文件。

| 源 | 目标 | 条数 | 大小 |
|---|---|---|---|
| `highperf01swn/data/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts/wav/` | `az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts/wav/` | 37,621 | 8,300,505,088 B |
| `…/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts_8k/wav/` | `…/ghostword/FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts_8k/wav/` | 37,621 | 4,152,375,600 B |
| `prepare.py` 输出的 `16k.jsonl` | `az://orngwus2cresco/data/boren/data/Evaluation/nonspeech_fsd_dtest_20261214_v1/16k.jsonl` | 37,621 行 | 27,914,782 B |
| `prepare.py` 输出的 `8k.jsonl` | `…/nonspeech_fsd_dtest_20261214_v1/8k.jsonl` | 37,621 行 | 28,253,371 B |

`catalog.json` 里记录了两个派生 manifest 的 sha256。
