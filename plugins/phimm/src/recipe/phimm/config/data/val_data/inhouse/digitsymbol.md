# DigitSymbol DTEST

Last updated: 12/15/2026

## 数据与口径

两个英文短音频集为 Numb3rs 和 In-Car，固定来源与发布位置见
`plugins/phimm/scripts/digitsymbol/prepare.py`。
正式数据根为 `az://orngwus2cresco/data/boren/data/Evaluation/digitsymbol_dtest_20261215_v1/`。
每条保留原始 UUID、WAV 来源、DisplayTranscription（`text`）、lexical
Transcription（`entity_transcription`），不裁剪音频、不改写参考。
准备工具保留原始 manifest 字节、校验 UUID/locale/WAV，发布后逐字节回读，拒绝覆盖不同内容。

- 解码使用 Display 风格及 English language hint，完整模型、greedy、关闭上下文，1×8 GPU。
- 在线原生指标为 DisplayTranscription 的 DT-TER，使用 `asr_inhouse_measure.eval_score`。
- MoE 对齐指标 **DWER** 为 GetMetrics 2.28.4.0 **`-d`**、locale `en-us`、默认 `relaxlevel=standard`。
  三列输入为 ID / hypothesis / **lexical `Transcription`**，不是 DisplayTranscription。
  把 DisplayTranscription 放入 Tran 列会得到错误的约 **60.10%**，不可作为基准。
- 独立 DT-TER 使用 TER 2.22.1 `getdfmetrics disfluencytolerant`，输入 DisplayTranscription，保留官方错误数、参考 token 数和 utterance 数并检查覆盖率。
- DWER 不假冒在线 DT-TER，也不把两者混算。没有 seed 时不计算收益。

## 正式入口

在仓库根执行，Python 环境需安装 phimm 及 SpeechInsight 运行依赖：

```bash
PYTHONPATH=plugins/phimm/src:. python -m plugins.phimm.scripts.digitsymbol.prepare --cache-dir /path/to/cache --publish
python plugins/phimm/submit.py --evaluate --config-name eval_digitsymbol_hint actor_rollout_ref.model.path=az://path/to/qwen_hf/
PYTHONPATH=plugins/phimm/src:. python -m plugins.phimm.scripts.digitsymbol.score --run-dir /path/to/eval_run --output-dir /path/to/audit
```

评分工具默认读取已发布 manifest，可用 `--manifest-root` 指向同目录结构的本地副本；
`--pack-dir` 可指定固定版本工具包，否则沿用仓库下载与校验机制。
`--metrics dwer` 只复用保存的生成离线重算 DWER，无需重新解码或重复 DT-TER。
所有输出保存原始 CLI 命令、日志、计数、输入 TSV、生成 SHA256、有效配置与完整 UUID 覆盖审计。
模型固定 runner、一次性报告生成器和旧错误口径的 summary 合并脚本不进入 main。

## 已有对齐结果

`alnum_digitsymbol_v4a_20261215` 的 Numb3rs lexical DWER 为 **10.0099%**，
MoE 给定参考 **10.02%**，差 **−0.0101pp**，满足 ≤0.10pp。
In-Car 为 **5.1785%**，无 MoE 参考；均复用已有生成离线评分，未新增 GPU 解码。
MoE 10.02 没有原始 run，以上仅为给定目标数值对齐，不声称逐条复现。
