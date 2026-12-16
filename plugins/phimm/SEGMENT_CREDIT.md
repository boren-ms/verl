# 反事实逐段奖励（segcf）

更新时间：2026-12-16 14:06 PST（西雅图时间）。本说明及实现使用了 AI 辅助，提交人须逐行审阅并自行运行相关测试后再批准合并。

## 方法与适用范围

默认的多段 ASR rollout 将 K 段新生成响应整体交给 `asr_vote.compute_score`，对整条父参考评分得到共享奖励 R。`counterfactual` 模式只对训练中的 K≥2 样本改变信用分配：

```text
d_i = R(greedy[:i] + [sampled_i] + greedy[i+1:]) - R(greedy)
reward_i = R(sampled) + beta * d_i
interaction = R(sampled) - R(greedy) - sum(d_i)
```

所有 R 都通过现有 `score_response` 的同一 scorer 注册项、同一整条父参考、同一份固定 greedy 原始测量值计算。传入的是有序的原始响应列表：不先提取 transcript，不切参考，不使用 aligner，也不重新解码混合链的后续段或重建其 context。混合链的其他段是已经生成的 greedy 响应。

`asr_vote` 在收集 greedy 原始测量值时返回 `score=0` sentinel；它不是公式中的 R(greedy)。本实现重新打分 greedy 整链，保留 lang/fmt 等绝对项。ReMax 的 baseline 仍是原来的收集值，不修改 advantage estimator、response token、logprob、mask 或多段输出协议。

K=1 时奖励、返回字段和打分次数完全不变；验证也不加逐段奖励。K≥2 时每条 sampled 链额外调用 scorer K+1 次（greedy 整链一次、K 个替换链各一次），不增加生成请求；已计算的 R(sampled) 直接复用。计时只覆盖这些额外的 CPU 打分，不包括解码。

## 配置

默认关闭，原有训练和验证的 reward/metrics 不变：

```yaml
asr:
  segment_cf:
    enable: false
    beta: 0.5
```

启用时使用已有 ReMax 配置和 `asr_vote` scorer：

```yaml
algorithm:
  adv_estimator: remax
asr:
  segment_cf:
    enable: true
    beta: 0.5
```

支持普通 Hydra override：`asr.segment_cf.enable=true asr.segment_cf.beta=0.5`。beta 必须有限且非负；beta=0 仍保留反事实诊断，但训练 reward 仍为共享 R。非 ReMax、single_segment=true、缺少 greedy 原始段、段数不一致或非法响应类型会报错，不静默回退。

当前目标分支没有 aligner segcredit 实现。本功能不将实验分支的 aligner 逻辑带入 main；若迁移旧配置时同时出现 `segment_cf.enable: true` 和旧 aligner 开关 `segment_credit.enable: true`，会明确报互斥错误，请二选一。开关键名与原实验及 ExpManager 的 rs6 移植一致。

无上下文训练已经由 main 支持，无须修改 context 代码：

```yaml
asr:
  context_aware:
    enable: true
    training_source: none
    validation_source: generated
    mode: text
    max_history: 2
```

这里 sampled 和 greedy 训练均不带历史上下文；验证仍使用自己生成的两段历史。不要将 `context_aware.enable` 关掉，否则验证也会失去历史。

## 指标

| 字段或指标 | 含义 |
| --- | --- |
| `reward-core/segcf_d/mean` | 当前收集批次所有参与信用分配的段的 d_i 均值 |
| `reward-aux/segcf_d/var` | 同一段集合的总体方差（ddof=0），另保留 std/min/max |
| `segcf_reward` | 实际用于该段训练的 R+beta*d_i |
| `segcf_R_greedy` | 同一 fixed baseline 下重新打分的 R(greedy) |
| `segcf_gap`、`segcf_sum_d` | R(sampled)-R(greedy)、sum(d_i) |
| `segcf_interaction`、`segcf_abs_interaction` | gap-sum(d_i) 及其绝对值，符号与原实验一致 |
| `segcf_extra_score_calls` | 每条链额外 scorer 调用次数 K+1 |
| `segcf_extra_seconds` | 每条链额外 CPU 打分耗时 |
| `reward-aux/segcf_extra_score_calls/sum`、`reward-aux/segcf_extra_seconds/sum` | 当前收集批次额外调用次数和耗时之和 |

`segcf_d`、`segcf_reward` 每段记录一次，其余链级字段只挂到第 0 段，避免被 K 倍重复累计。所有字段沿用 `reward-core/.../mean` 和 `reward-aux/.../{std,min,max}` 聚合。并行打分的耗时之和不等于训练 step 的 wall time。只给 segcf 成本字段增加 sum，不改变既有其他 `_seconds` 指标。

## A1 / N1 示例及逐项差异

配置目录为 `src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/`：

- A1：`remax_2611s3a_org_sc23_v2d_eurs_segcf.yaml`。
- N1：`remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx.yaml`。

两者均从目标分支的 `remax_2611s3a_org_sc23_v2d_eurs.yaml` 继承，保持原数据 manifest、顺序、batch、学习率和 scorer 参数；N1 在 A1 上只关训练历史并换实验名。相对 v2d_eurs 的完整主动差异：

| 键 | v2d_eurs | A1 | N1 |
| --- | --- | --- | --- |
| `asr.segment_cf.enable` | false | true | true |
| `asr.segment_cf.beta` | 0.5（未生效） | 0.5 | 0.5 |
| `asr.context_aware.training_source` | generated | generated | none |
| `asr.expected_training_steps` | 2734 | 1367 | 1367 |
| `trainer.total_training_steps` | 2734 | 1367 | 1367 |
| `trainer.total_epochs` | 2 | 1 | 1 |
| `trainer.nnodes` | 2 | 1 | 1 |
| `trainer.experiment_name` | v2d_eurs 名称 | 后缀 _segcf | 后缀 _segcf_noctx |

实验名派生的 checkpoint、validation 及输出目录随之改变，以避免覆盖旧实验。其余 resolved 配置由 `test_segcf_recipes_only_change_credit_context_budget_and_topology` 做完整相等断言，不是只核对部分键。保持 `n_gpus_per_node=8`、global batch=128、lr=2.4e-6、constant scheduler、验证 generated/text/history=2；175056 行每遍 floor(175056/128)=1367 updates。

这与 `811721a3d` 启动的 A1/N1 设置等价，而不是续训到 2734 步的 resume 配置。复用同名示例启动新实验时，必须设置独立实验名和输出路径；本任务没有启动 GPU 训练。

### 与原实验实现的差异

- 数学定义、同一 scorer/父参考/fixed greedy 测量值、interaction 符号、ReMax baseline 和默认 K=1 行为一致。
- 开关键名与 `811721a3d` 及 rs6 的 `asr.segment_cf.enable/beta` 一致，默认关闭、beta=0.5；明确拒绝原来的 `single_segment=true` 实验选项，K=1 始终不变。
- 新增 d_i 的显式总体方差、额外 scorer 调用次数及 step 总数；耗时 sum 仅限 segcf，不给原有其他耗时指标增加新键。
- 新增入口处配置检查、ReMax 限制和段列表/类型校验；缺 baseline 或段数不匹配直接报错。
- 不移植 aligner segcredit、参考切分、junction，也不复制已有 no-context 解码逻辑或额外 N0 配置。
- 本功能基于最新 main，而不是回退到实验快照。main 已更新英文 TN、验证 normalizer/CORAAL macro 和音频 resampling 等基础逻辑；这些改动全部保留，不声称本 PR 能逐 bit 复现 `811721a3d` 的训练或历史评测数值。本 PR 不修改任何 scorer、normalizer 或音频模块。

## 交付与验证记录

- 基于 `origin/boren/main_2611_dev` 的 `e37fa5481271b8cac8a2d3a6456c5e767e838155`，分支 `feat/segcf-counterfactual-reward`。
- 原实现：`exp/longform-segcf` 的 `811721a3dcf6e3fc1d446d35240b965546be3832`。只通过 Git 对象读取，未 checkout 或修改训练 workspace。
- [segcf 实验结论与原始证据](https://github.com/boren-ms/asr-exp-results/tree/main/longform-asr/runs/segcf-20261214/) 是独立实验线的结论来源；本移植不产生新的效果结论。
- 重复工作检查：已在 `verl-project/verl` 搜索 open PR 的 `segcf in:body`、`segment counterfactual`，在 `boren-ms/verl` 搜索 `segcf`、`counterfactual segment`，未找到相同 PR。没有关联 issue 编号；fork 禁用 issues，上游 segcf issue 搜索无结果，因此没有可执行 `gh issue view <number>` 的编号。ExpManager 的训练专用移植不另开 PR，由协调者对齐。
- CPU 测试命令：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q plugins/phimm/tests/test_segment_cf.py plugins/phimm/tests/test_agent_loop.py plugins/phimm/tests/test_native_recipe.py plugins/phimm/tests/test_segment_reward.py plugins/phimm/tests/test_asr_metrics.py plugins/phimm/tests/test_context_prompt.py plugins/phimm/tests/test_reference_context.py`。
- 独立原实现数值对照：以 seed=0、K=1/2/3/5/6/10 各 25 组、含相邻段 interaction 的固定 scorer，分别对照 `811721a3d` 和 rs6 `c30d0a17248bddd6841a3396e20e154240484cf6` Git 对象中的原 `counterfactual_scores`，除计时和新增计数外共 300 组结果完全一致。
- 集成对照：复用 rs6 的 frozen sc4 `c0718b9d1` fixture，永久覆盖 K=1/2/6/10、on/off 八组真实 `asr_vote` 对照；另对 rs6 的实际生产方法做了同样八组对照。比较 reward、baseline、response IDs 和全部原诊断字段，仅排除耗时、新增调用计数及 K=1 有意移除的 greedy texts 元数据（包括 detail 中的副本）。
- 相对 rs6：d_i 数学定义与开关键名完全一致；额外增加方差、成本计数与 sum、入口/类型/互斥检查。beta=0 在 rs6 中跳过反事实计算，本实现仍产生诊断但奖励仍是共享 R；K=1 不保存 greedy texts、single_segment=true 报错，以满足正式功能的 K=1 严格不变契约。
- Python 环境由 `uv` 单独创建，torch 为 CPU wheel，限制 OMP/MKL 单线程；没有使用 GPU 或远程训练资源。相关测试与 lint 最终结果在 PR 描述记录。
- 仓库全局 pre-commit 的 docs 时间、license、test layout 检查存在与本改动无关的基线失败；逐项路径和命令记录在 PR 描述，不修改无关文件来掩盖问题。目标分支的现有 CPU workflow 仅匹配 main/v0.*，不会自动跑此插件测试；应由维护者的 CPU 环境运行上述命令，不能将“没有 checks”视为已通过。

## 人工合入门槛

本 PR 先以 Draft 提交，暂不请求合并。仓库 owner 是人工提交责任人；owner 尚需逐行审阅全部改动，并亲自在 CPU 环境运行上述测试命令及 pre-commit。AI worker 的测试不替代人工测试，也不自动授权合并。

## 本次验证结果与文件清单

- 上述七个测试文件：512 passed（59.83s）；新增手算、真实 scorer、K=1/off 严格不变、边界校验和 frozen 对照均包含在内。
- rs6 生产方法只读对照：8 passed；两份原 helper 数值对照：共 300 组完全一致。
- 改动 Python 文件的 ruff、ruff-format、mypy 均通过；git diff --check 通过。完整 pre-commit 已执行，但 docs 时间、license、test layout 的全仓检查存在基线失败；naming 检查还扫入本地 .venv 的第三方 ray 文件。
- 额外尝试 test_adapter.py：12 项通过，1 项 vLLM 依赖测试未纳入纯 CPU 命令，TransferQueue/trainer 集成导入因当前隔离环境缺 peft 中断；不将这些未完成项目计为通过，也不修改无关 trainer 代码。

改动文件（相对仓库根目录）：

| 文件 | 用途 |
| --- | --- |
| plugins/phimm/src/recipe/phimm/agentic/segment_cf.py | 配置校验和反事实打分 |
| plugins/phimm/src/recipe/phimm/agentic/agent_loop.py | baseline 原始响应及逐段奖励集成 |
| plugins/phimm/src/recipe/phimm/agentic/scoring.py | d_i 方差及成本求和 |
| plugins/phimm/src/recipe/phimm/main_asr_remax.py | 入口 fail-fast |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/base.yaml | 默认关闭的正式配置 |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf.yaml | A1 示例 |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx.yaml | N1 示例 |
| plugins/phimm/tests/test_segment_cf.py | 手算、契约与 frozen 对照 |
| plugins/phimm/tests/fixtures/segcf_c0718b9d1_agent_loop.txt | rs6 已使用的原实现快照 |
| plugins/phimm/tests/test_native_recipe.py | resolved 配置完整 diff 测试 |
| plugins/phimm/SEGMENT_CREDIT.md | 中文方法、配置、差异与验证报告 |
| plugins/phimm/README.md | 文档入口 |
