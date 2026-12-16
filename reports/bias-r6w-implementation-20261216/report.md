# r6w40 生产实现与 C1/C2 EER 交接

Last updated: 2026-12-16

## 范围和基线

- 开发基线：`origin/boren/main_2611_dev`，`ccdb1b446`。
- 本次开始时的分支：`exp/bias-hotword-r4r6`，commit `3f6f58d919ed46a836a35082c26018ac05d6b1b6`。
- 只做代码、CPU 测试和冻结轨迹回放；本 worker 不运行 GPU，不创建 PR；两组 GPU 由 ExpManager 提交。
- EER 主指标为 banking/medical/shiproom/product/meetings 五集等权；A 为既有 v3 s1826 text H2，22.67；所有收益采用 `1 - B/A`。

## 实现

### r6w

公开配置 `asr.context_aware.bias_selector: r6w` 在 `RuleSelector` 内精确映射到已冻结的 `r6w40`，没有重新实现另一套筛选逻辑。R6 抽取的全部候选拆成单词，保留原规范化（含 dr/doctor、所有格、连字符拆词），去掉 `COMMON | BAD | NUMBER_WORDS | FILLERS` 和无字母项；额外从原文补入 `wordfreq.zipf_frequency < 4.0` 的词。4.0 门槛只用于额外补词，不二次删除 R6 本已抽中的非排除词。按最近真实出现位置排序、去重，每个 form 都是单词。

`max_history=1000`、`max_terms=1000`。原有 `BiasPrompt.fit` 和音频 processor 展开后的 4096 完整 prompt 保护保留；超限只删最老条目，不截音频；`asr_bias_terms_dropped` 仍记录条数上限与 token 保护删除的总数。

### bias_format

- 默认 `verl`：原热词提示语 `Pay extra attention to the following phrases/words:` 不变，语言提示和热词仍各自换行；r4/r6 的默认输出字节不变。
- 可选 `moe`：`<audio>` 后先换行，随后语言提示与热词指令在同一行，以空格隔开；提示语为 `Pay extra attention to the following phrases:`，星号、条目顺序和别名沿用原实现。空词表的首段也走同一格式。
- 这是对 `/home/boren/code/MoE` commit `25270fcc3e43de3ad5b5417e0f00b7a4b5f8aab2` 的 `phyagi/datasets/blob_chunk_alm/transforms/utils.py:537–580` 的 `instruction_first + bias_after_audio` 拼法对齐；不把 `<audio>` 后的换行误改为空格。生产 helper 保留音频前任务指令和格式 suffix，只合并音频后的语言/脚本/热词提示。
- `BiasPrompt.fit` / `drop_oldest` 会保留格式标记，实际 chat template 和音频展开后的 token 保护仍覆盖 C2。`moe` 要求最后一条 user prompt 恰有一个 `<audio>`，不满足则明确报错。

## 冻结回放验收口径

输入沿用上份报告冻结的 A/B2 原始输出、官方 SpeechInsight 规范化映射、`word-segments.json.gz`、`word-summary.json`。每种历史均 125 录音、3889 段。逐段验证新 `r6w` 和旧 `r6w40` 的全部 entries/forms/order 相等，并逐段核对原表条数、热词指令 token 数和 dropped；同时重新核对覆盖和预算后表长统计。覆盖仍沿用多词实体所有内容词都在表内的严格口径，不等于完整短语抄写成功。

| 历史 | ③ 覆盖 | 161 历史错误覆盖 | 原条数均值/最大 | T1000 后条数均值/最大 | 预算后热词指令 token 均值/最大 | 条数截断段 | 热词指令额外 4096 截断段 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 73/73 | 76/161 | 366.2800 / 1208 | 363.7652 / 1000 | 1264.1941 / 3483 | 137/3889 | 0/3889 |
| B2 | 69/73 | 73/161 | 364.5459 / 1200 | 362.3793 / 1000 | 1258.1607 / 3482 | 129/3889 | 0/3889 |

表中 token 是原冻结审计的完整热词指令（含提示语、标点、别名），不是声学展开后的完整 chat prompt。原始无条数上限表分别有 4/3 段热词指令超过 4096；先 T1000 后已低于 4096，不能把这 4/3 段说成实际 token 截断。真正音频展开后的 4096 保护由 agent-loop 合成音频单测覆盖；C1/C2 的实际生成轨迹仍须在 GPU 结果里审计，不能拿 A/B2 冻结轨迹保证新轨迹永不截断。

旧反事实只对 B2 冻结轨迹估计：EER 22.67 → 22.26（收益 +1.8%），不是 C1/C2 实测或保证。新 word-level 表只提高可见内容词覆盖，不直接保证声学修复；MoE 的 `PieceSampler` 条目是 1–5 词片段，单词属于其一词子分布，并非完整训练分布。

## CPU 验证

先查 `bls`，选择已有 `remax-segcf-a1-n1-critical` 节点；检查时 load 23.92/19.03/18.49（128 CPU），可用内存 1.4 TiB。源码通过内部 bpush 快照 archive 到 `/tmp/bias-r6w-implementation-code`，不改训练 checkout。计算设 `nice 19`、`ionice -c 3`、`taskset -c 121`、各数学库单线程、`CUDA_VISIBLE_DEVICES=`，命令见 `run_cpu.sh`。

测试覆盖：r6w/r6w40 单测及 7778 段冻结回放；r4/r6 默认 prompt 字节回归；MoE 单行提示与不修改输入；格式经过裁剪仍保留；两种格式的完整声学展开预算保护及 dropped 落盘；Hydra 配置仅改变授权条件；原有 agent-loop、context、语言提示回归。内部源码快照 `2818339a5081891d49af929842cad2fb0d2b06d0` 上 **396 passed, 2 skipped，96.24 秒**；测试结果与依赖 preflight 见同目录证据文件。两个 skip 仅为旧 ropefish r4/r6 fixture 不在当前节点；本次 A/B2 r6w 冻结回放两项均实际运行并通过，不是 skip。

提交前 hooks 中 ruff、format、mypy、生成配置、docstring、设备 API、DataProto、命名及 compile 均通过。三个全仓库检查存在本次范围外失败：5 份既有 docs 缺少 Last updated；`.github/skills/ppt-master/scripts/tests/test_dogfood_template_material_fixes.py` 缺 license；既有 `tests/skills` 和 `tests/recipe` 布局不满足仓库白名单。未修改这些文件，只在重试提交时跳过 `check-docs-time-info,check-license,validate-structure`。待推送的完整差异（含此前未推的诊断/高精度报告）已扫描 private key、Azure SAS sig、GitHub/API token 等模式，未发现密钥。

## ExpManager 运行交接

两份配置均继承 B2，模型路径、Display/英语提示、评分、manifest、生成历史、完整链和 4096 限制不变；只改变 selector/format 和用于输出隔离的 experiment_name。

| 条件 | 配置路径（`plugins/phimm/src/recipe/phimm/config/v2611_dev/eval/` 下） | selector | format |
| --- | --- | --- | --- |
| C1 | `eval_eer_bias_c1_r6w.yaml` | r6w | verl |
| C2 | `eval_eer_bias_c2_r6w_moe.yaml` | r6w | moe |

依赖 bundle **不需要更新内容**：沿用 `/tmp/bias-r4r6-runtime-complete.tar.gz`，SHA256 `e01d31898d36d0898d203b208df9f3168a97d87d13c4cd3094414e85a982f33c`，固定 nltk 3.9.2、wordfreq 3.1.1、rapidfuzz 3.14.3，加 POS tagger 与 WordNet。仍必须在每个新 Ray 节点分发并运行 `reports/bias-mode-hotword-sim-20261215/dependency_preflight.py`；仅 driver 成功不代表 worker 可用。C1/C2 继承 B2 的 NLTK_DATA/PYTHONPATH runtime_env 传递设置。不得在共享训练环境原地升级依赖。

以下仅为交给 ExpManager 的 recipe 命令，本 worker 未执行：

```bash
export REPO=/root/code/verl
export NLTK_DATA=/tmp/bias-r4r6-runtime/nltk_data
export PYTHONPATH="/tmp/bias-r4r6-runtime/deps:$REPO/plugins/phimm/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
uv run --no-project --python /opt/conda/bin/python -m recipe.phimm.main_asr_eval \
  --config-name eval_eer_bias_c1_r6w \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  trainer.experiment_name=eval_eer_v3_s1826_bias_c1_r6w_h1000_t1000
uv run --no-project --python /opt/conda/bin/python -m recipe.phimm.main_asr_eval \
  --config-name eval_eer_bias_c2_r6w_moe \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  trainer.experiment_name=eval_eer_v3_s1826_bias_c2_r6w_moe_h1000_t1000
```

ExpManager 保持自身 Ray/pool preflight、独立 output_dir/durable Azure 归档及冷启动依赖分发；不可覆盖 B2。评分冻结 SpeechInsight 2.28.4 GetMetrics `--nondisfluency -l en-us`，完整 125 录音/3889 段，并保存各段实际 context、词表、dropped。主表给五集等权及收益 `1-B/A`，实体加权放附表。GPU 预算估计每组 1–2.5 GPUh，两组 2–5 GPUh（8 GPU 下约每组 7.5–18.75 分钟，不含排队/冷启动）；以 ExpManager 实际吞吐修正，不视为已花费。

## C2 完整 prompt 示例

生产代码从 B2 的真实 medical 历史输出渲染；保留整个 user prompt，不省略词条，见 `c2-user-prompt.txt`；完整 messages、录音 ID、段号、条数与 token 信息见 `c2-example.json`。这里是用于验证拼接的冻结历史示例，不是假称 C2 已完成 GPU 解码。`<audio>` 是实际模型音频占位符，音频数据由现有 processor/vLLM 传入；不是字面转录文本。
