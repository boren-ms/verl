# 现成 bias 动态热词离线模拟

原生 bias 网格报告：`report.md`，完整逐设置指标：`all-metrics.csv`。

最新 R4/R6 实现与主人指定 T1000 结果：`implementation-report.md`、`r4r6-all-metrics.csv`；
交给 ExpManager 的配置、依赖 bundle、启动前校验和运行命令：`decode-runbook.md`。
代码提交为 `3068ccb1fcac9af99eaffb6a79ab59119c30faca`，仅本地提交。

## 范围

仅 CPU、仅现成解码结果的流式离线模拟，不加载模型权重、不做解码、不使用 GPU。直接 import 现成 `ContextPrompt` / `_bias_terms`，不是另写一个近似收集器。结果只是冻结错误位置下的理想修复上限。

参数网格为 max_history 2 / 4 / 1000 与 max_terms -1 / 50 / 100 / 200，filter_common / filter_numbers / filter_fillers 均为默认 true。并排复算出现 1 次即收、不限表长的 R2 与 R4。

## 代码与来源

- `bias_sim.py`：独立 bias 状态、实际 display 评分、覆盖、token 全表极值、照抄暴露。
- `context_prompt_snapshot.py`：远程现成源码的只读原样快照，真实执行从原代码路径 import；通过 `CONTEXT_PROMPT_SOURCE` 可指定相同 SHA 的快照位置。
- `collector.py`、`simulate_remote.py`、`evaluate.py`、`rules.py`：原样复用 ropefish 报告，未修改。
- `test_bias.py`：现成行为与模拟先评价后 observe 的定向测试。
- `audit_results.py`：R2/R4 回归、oracle 分母、最大 token 表原生重放与合法历史来源审计。
- `audit_runtime.py`：本次资源、实际源码与评分器/normalizer/cache SHA。
- `render_report.py`：中文 Markdown、完整 CSV 和 20 个代表例子的生成器。

冻结依赖与分段事件来自：

1. `/home/boren/orca/workspaces/verl/ropefish/reports/dynamic-hotword-rules-v2-20261215/`
2. `/home/boren/orca/workspaces/verl/gramma/reports/eer-history-keyword-oracle-20261215/`
3. `/tmp/hotword-route-20261215/` 的 OpenLong 既有对齐与 E7 `bbd5f52d3` normalizer。

prepared pickle 必须来自这些可信冻结来源；不接受不可信 pickle。大体积原始解码、prepared 缓存和模型权重不提交。独立规范化映射、命中列表和最大表保留以便复核。

## 复现

先用 `zsh -ic bls` 检查 Running 节点资源，不恢复 Paused pool。本次使用 `remax-segcf-a1-n1-critical-0`，原生bias网格远程分析绑 CPU120；追加R4/R6复算限 CPU120/121、录音间最多2进程，1200项EER统计与原单核版本完全一致。均为nice19、ionice3、各进程单线程，EER/OpenLong 串行，`CUDA_VISIBLE_DEVICES=`。不修改或安装到训练环境，使用已有 uv 和 Python 3.12.9。

将本目录脚本上传 `/tmp/bias-mode-hotword-sim-20261215/`，并确认 `run_cpu.sh` 中三个冻结缓存目录及依赖路径存在后：

```sh
brix ssh remax-segcf-a1-n1-critical-0 bash /tmp/bias-mode-hotword-sim-20261215/run_cpu.sh
```

本地报告仅使用已返回的小型结果，不在本地重跑大规模模拟：

```sh
uv run --no-project --python 3.12 python reports/bias-mode-hotword-sim-20261215/render_report.py
```

`*-summary.json` 是逐设置/逐集及 micro 汇总，macro 从逐集未舍入值计算；`*-hits.json.gz` 是逐错误事件命中，`*-maxima.json.gz` 是所有真实表精确计 token 后的极值证据（最大 token 表不要求恰好也是最大条目表）。`representative-examples.json` 含 20 个代表例子的完整原始来源段，`eer-examples.json.gz` 含全部 EER 差集。

`runtime-audit-current.json` 为本次审计；`runtime-audit-previous.json`、`tokenizer-comparison.json`、`speechinsight_tools_manifest.json` 为复用的冻结审计。三套模型 tokenizer 四个核心文件 SHA 一致性会针对当前实际 tokenizer 再核对。

## 限制

不把宽松词交集当作严格实体命中，不把未超 4096 的词块当作完整多模态 prompt 一定不超限；bias 会替换 text 历史，不能假装仍保留前 2 段 H2 原文。收益统一为 `1 − B/A`，没有声称实际模型识别收益。

仅生成本工作区报告目录并本地 commit，不改共享分支、不 push、不提交 PR；AI 辅助内容如用于 PR，仍需提交人逐行理解、复核和运行测试。
