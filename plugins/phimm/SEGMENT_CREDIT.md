# 反事实逐段奖励（segcf）

更新时间：2026-12-16 14:52 PST（西雅图时间）。本说明及实现使用了 AI 辅助，提交人须逐行审阅并自行运行相关测试后再批准合并。

## 方法与适用范围

默认的多段 ASR rollout 将 K 段新生成响应整体交给 `asr_vote.compute_score`，对整条父参考评分得到共享奖励 R。`counterfactual` 模式只对训练中的 K≥2 样本改变信用分配：

```text
d_i = R(greedy[:i] + [sampled_i] + greedy[i+1:]) - R(greedy)
G = R(sampled)
reward_i = alpha * G + beta * d_i
baseline_i = alpha * b
advantage_i = reward_i - baseline_i = alpha * (G - b) + beta * d_i
interaction = R(sampled) - R(greedy) - sum(d_i)
```

上述 advantage 公式以 `algorithm.use_kl_in_reward=false`、末 token outcome reward 为前提。若启用 reward-KL，最终 advantage 还会包含 KL 奖励项；`segcf_adv_global` 与 `segcf_adv_segment` 两项日志不包含该项，不能当作含 KL 的最终完整 advantage。

所有 R 都通过现有 `score_response` 的同一 scorer 注册项、同一整条父参考、同一份固定 greedy 原始测量值计算。传入的是有序的原始响应列表：不先提取 transcript，不切参考，不使用 aligner，也不重新解码混合链的后续段或重建其 context。混合链的其他段是已经生成的 greedy 响应。

`asr_vote` 在收集 greedy 原始测量值时返回 `score=0` sentinel；它不是公式中的 R(greedy)。本实现重新打分 greedy 整链，保留 lang/fmt 等绝对项。b 表示 ReMax 原本使用的 baseline 收集值，不能拿重新打分的 R(greedy) 替代 b。对于启用功能的训练 K≥2 样本，`ASRWorker._run_prompt` 在写入 `reward_baselines` 时将 b 乘 alpha；原始 `greedy_reward`（含 scorer 的 fixed greedy 测量值）保持不变。TQ 将这个已缩放 baseline 随每段 reward 一起入队，现有 ReMax estimator 无需修改，即得上式，不使用 baseline override 补偿 reward。

alpha 默认 1.0，beta 默认 0.5：reward 和 baseline 数值/序列化位模式保持原实现一致（仅新增日志字段）。alpha=0 时 reward=beta*d_i、baseline=0，所以 advantage=beta*d_i，不会残留 -b；alpha=0.5 时整链 advantage 变为原来的一半。alpha、beta 必须有限且非负，不能同时为零。

手算回归示例：G=6、b=1.5、重新打分的 R(greedy)=2、两个替换链得分 4 和 1，故 d=[2,-1]。alpha=beta=0.5 时 reward=[4,2.5]、baseline=0.75，真实 ReMax estimator 给出 advantage=[3.25,1.75]；整链分量均值为 2.25，单段分量均值为 0.25。该测试刻意让 b≠R(greedy) 且 b≠0，以防只缩放 reward 或错用重新打分的 greedy。

K=1 时奖励、返回字段和打分次数完全不变；验证也不加逐段奖励。K≥2 时每条 sampled 链额外调用 scorer K+1 次（greedy 整链一次、K 个替换链各一次），不增加生成请求；已计算的 R(sampled) 直接复用。计时只覆盖这些额外的 CPU 打分，不包括解码。

alpha 只作用于启用功能的训练 K≥2 样本，K=1 的 reward 与 baseline 都不乘 alpha，仍是原来的 G 与 b，advantage=G-b；开关关闭和验证路径同样不变。这是为保持单段训练的旧行为，而不是把 alpha 当全局学习率；当 alpha≠1 时，K=1 与 K≥2 的整链 advantage 尺度会不同，混合训练时需明确接受这种权重变化。

### 通用 TransferQueue 奖励保护

目标 main 的 `_agent_loop_postprocess` 原先无条件把最后一段的奖励和 metadata 覆盖到前面各段，影响所有由 agent loop 独立评分各段的训练，并非 segcf 特有问题。本 PR 恢复 `811721a3d` 的保护：只为 `reward_score is None` 的输出回填最终共享奖励，已评分输出（包括合法的零奖励）及其 metadata 原样保留。不移植旧实验的 baseline override；默认共享 R、关闭 segcf 和 K=1 的结果不变。此保护也与 rs6 后续修复 `152a26f3ce25318e1f241e14c51e5bcd9f566ddd` 行为一致。

## 配置

默认关闭，原有训练和验证的 reward/metrics 不变：

```yaml
asr:
  segment_cf:
    enable: false
    alpha: 1.0
    beta: 0.5
    timeout_seconds: 60.0
```

启用时使用已有 ReMax 配置和 `asr_vote` scorer：

```yaml
algorithm:
  adv_estimator: remax
  use_kl_in_reward: false
asr:
  segment_cf:
    enable: true
    alpha: 1.0
    beta: 0.5
```

支持普通 Hydra override：`asr.segment_cf.enable=true asr.segment_cf.alpha=1.0 asr.segment_cf.beta=0.5`；纯 d_i 训练可设 `alpha=0.0 beta=0.5`（完整键名仍为 `asr.segment_cf.alpha/beta`）。alpha、beta 必须有限且非负、不可同时为零；beta=0 且 alpha>0 仍保留反事实诊断，但训练 reward 为 alpha*G。非 ReMax、single_segment=true、缺少 greedy 原始段、段数不一致或非法响应类型会报错，不静默回退。

额外 CPU 打分使用 `asr.segment_cf.timeout_seconds`（默认 60，有限且大于零），从工作线程开始计算计时，在每次 scorer 调用前后检查协作式 deadline；超时就不再启动下一个候选，当前 rollout 按既有 failure 路径结算，不回退共享奖励。scorer 异常附带 uid、K、候选名称（greedy 或从 0 开始的 segment[index]）并保留原始 cause。这里不是单次 scorer 的硬 wall-time 上限：Python 无法安全终止运行中的线程，若单次 scorer 卡住必须等它返回；没有使用 `wait_for` 丢弃仍运行的线程，也不会因本功能的 deadline 提前返回而积累后台孤儿任务。打分仍由既有 asyncio 默认 executor 管理，不增加独立线程池或并发生成。调用 helper 而不显式传 deadline 时保留旧行为。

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
| `segcf_reward` | 实际用于该段训练的 alpha*G+beta*d_i |
| `reward-core/segcf_alpha/mean` | 参与反事实信用分配的段的 alpha 均值 |
| `reward-core/segcf_adv_global/mean` | 实际整链 advantage 分量 alpha*(G-b) 的段均值 |
| `reward-core/segcf_adv_segment/mean` | 实际单段 advantage 分量 beta*d_i 的段均值 |
| `segcf_R_greedy` | 同一 fixed baseline 下重新打分的 R(greedy) |
| `segcf_gap`、`segcf_sum_d` | R(sampled)-R(greedy)、sum(d_i) |
| `segcf_interaction`、`segcf_abs_interaction` | gap-sum(d_i) 及其绝对值，符号与原实验一致 |
| `segcf_extra_score_calls` | 每条链额外 scorer 调用次数 K+1 |
| `segcf_extra_seconds` | 每条链额外 CPU 打分耗时 |
| `reward-aux/segcf_extra_score_calls/sum`、`reward-aux/segcf_extra_seconds/sum` | 当前收集批次额外调用次数和耗时之和 |

`segcf_d`、`segcf_reward`、`segcf_alpha` 和两个 advantage 分量每段记录一次，其余链级字段只挂到第 0 段，避免被 K 倍重复累计。整链 advantage 分量中的 gap 是 G-b，不能直接使用诊断字段 `segcf_gap=G-R(greedy)`，因为 b 可能是 sentinel，与重新打分的 R(greedy) 不同。两个分量之和就是 ReMax advantage（入队 float32 量化按原 trainer 精度处理）。所有字段沿用 `reward-core/.../mean` 和 `reward-aux/.../{std,min,max}` 聚合。并行打分的耗时之和不等于训练 step 的 wall time。只给 segcf 成本字段增加 sum，不改变既有其他 `_seconds` 指标。

## A1 / N1 示例及逐项差异

配置目录为 `src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/`：

- A1：`remax_2611s3a_org_sc23_v2d_eurs_segcf.yaml`。
- N1：`remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx.yaml`。

两者均从目标分支的 `remax_2611s3a_org_sc23_v2d_eurs.yaml` 继承，保持原数据 manifest、顺序、batch、学习率和 scorer 参数；N1 在 A1 上只关训练历史并换实验名。相对 v2d_eurs 的完整主动差异：

| 键 | v2d_eurs | A1 | N1 |
| --- | --- | --- | --- |
| `asr.segment_cf.enable` | false | true | true |
| `asr.segment_cf.alpha` | 1.0（未生效） | 1.0 | 1.0 |
| `asr.segment_cf.beta` | 0.5（未生效） | 0.5 | 0.5 |
| `asr.segment_cf.timeout_seconds` | 60（未生效） | 60（协作式） | 60（协作式） |
| `asr.context_aware.training_source` | generated | generated | none |
| `asr.expected_training_steps` | 2734 | 1367 | 1367 |
| `trainer.total_training_steps` | 2734 | 1367 | 1367 |
| `trainer.total_epochs` | 2 | 1 | 1 |
| `trainer.nnodes` | 2 | 1 | 1 |
| `trainer.experiment_name` | v2d_eurs 名称 | 后缀 _segcf | 后缀 _segcf_noctx |

实验名派生的 checkpoint、validation 及输出目录随之改变，以避免覆盖旧实验。其余 resolved 配置由 `test_segcf_recipes_only_change_credit_context_budget_and_topology` 做完整相等断言，不是只核对部分键。保持 `n_gpus_per_node=8`、global batch=128、lr=2.4e-6、constant scheduler、验证 generated/text/history=2；175056 行每遍 floor(175056/128)=1367 updates。

这与 `811721a3d` 启动的 A1/N1 设置等价，而不是续训到 2734 步的 resume 配置。复用同名示例启动新实验时，必须设置独立实验名和输出路径；本任务没有启动 GPU 训练。

### 与原实验实现的差异

- 默认 alpha=1 时数学定义、同一 scorer/父参考/fixed greedy 测量值、interaction 符号、ReMax baseline 和 K=1 行为一致；新增 alpha≠1 允许分别缩放 K≥2 的整链 reward 与 baseline，证明见方法部分。
- 开关键名与 `811721a3d` 及 rs6 的 `asr.segment_cf.enable/beta` 一致，默认关闭、beta=0.5；明确拒绝原来的 `single_segment=true` 实验选项，K=1 始终不变。
- 新增 d_i 的显式总体方差、额外 scorer 调用次数及 step 总数；耗时 sum 仅限 segcf，不给原有其他耗时指标增加新键。
- 新增入口处配置检查、ReMax 限制和段列表/类型校验；缺 baseline 或段数不匹配直接报错。
- 恢复原实验的通用 TQ 已评分段保护；rs6 初版 `c30d0a172` 同样遗漏该保护，后续 `152a26f3c` 已修复，本 PR 与后续版本保护逻辑一致（仅未复制解释性注释）。
- 新增额外 CPU 打分的协作式 deadline 及 uid/K/候选错误上下文；不声称可终止单次卡住的 scorer。
- 不移植 aligner segcredit、参考切分、junction，也不复制已有 no-context 解码逻辑或额外 N0 配置。
- 本功能基于最新 main，而不是回退到实验快照。main 已更新英文 TN、验证 normalizer/CORAAL macro 和音频 resampling 等基础逻辑；这些改动全部保留，不声称本 PR 能逐 bit 复现 `811721a3d` 的训练或历史评测数值。本 PR 不修改任何 scorer、normalizer 或音频模块。

## 交付与验证记录

- 基于 `origin/boren/main_2611_dev` 的 `e37fa5481271b8cac8a2d3a6456c5e767e838155`，分支 `feat/segcf-counterfactual-reward`。
- 原实现：`exp/longform-segcf` 的 `811721a3dcf6e3fc1d446d35240b965546be3832`。只通过 Git 对象读取，未 checkout 或修改训练 workspace。
- [segcf 实验结论与原始证据](https://github.com/boren-ms/asr-exp-results/tree/main/longform-asr/runs/segcf-20261214/) 是独立实验线的结论来源；本移植不产生新的效果结论。
- 重复工作检查：已在 `verl-project/verl` 搜索 open PR 的 `segcf in:body`、`segment counterfactual`，在 `boren-ms/verl` 搜索 `segcf`、`counterfactual segment`，未找到相同 PR。没有关联 issue 编号；fork 禁用 issues，上游 segcf issue 搜索无结果，因此没有可执行 `gh issue view <number>` 的编号。ExpManager 的训练专用移植不另开 PR，由协调者对齐。
- CPU 测试命令：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q plugins/phimm/tests/test_segment_cf.py plugins/phimm/tests/test_segment_cf_tq.py plugins/phimm/tests/test_agent_loop.py plugins/phimm/tests/test_native_recipe.py plugins/phimm/tests/test_segment_reward.py plugins/phimm/tests/test_asr_metrics.py plugins/phimm/tests/test_context_prompt.py plugins/phimm/tests/test_reference_context.py`。
- 独立原实现数值对照：以 seed=0、K=1/2/3/5/6/10 各 25 组、含相邻段 interaction 的固定 scorer，分别对照 `811721a3d` 和 rs6 `c30d0a17248bddd6841a3396e20e154240484cf6` Git 对象中的原 `counterfactual_scores`，除计时和新增计数外共 300 组结果完全一致。
- agent-loop 协议对照：复用 rs6 的 frozen sc4 `c0718b9d1` fixture，永久覆盖默认 alpha=1 下 K=1/2/6/10、on/off 八组真实 `asr_vote` 对照；另对 rs6 的实际生产方法做了同样八组对照。比较 reward（包括浮点字节）、baseline、response IDs 和全部原诊断字段，仅排除耗时、新增调用计数、alpha/advantage 三个新增日志字段及 K=1 有意移除的 greedy texts 元数据（包括 detail 中的副本）。旧侧现独立加载冻结且校验 SHA256 的历史 helper，不再注入待测 helper；另有 150 组含空段及相邻段 interaction 的永久数值对照。这些 agent-loop 层对照不代替 TQ 后处理验证。
- 相对 rs6：d_i 数学定义与原开关键名完全一致；额外增加 alpha（默认 1）、K≥2 的 baseline 同步缩放、实际 advantage 分量日志、方差、成本计数与 sum、入口/类型/互斥检查。beta=0 在 rs6 中跳过反事实计算，本实现仍产生诊断，默认 alpha=1 时奖励仍是共享 R；K=1 不保存 greedy texts、single_segment=true 报错，以满足正式功能的 K=1 严格不变契约。
- review 之后新增 `test_segment_cf_tq.py`：从真实 ASR 输出到生产 TQ 后处理、生产 `AgentLoopOutput.as_dict` 和真实 `list_of_dict_to_tensordict` 序列化，再检查待入队 `rm_scores`、各段 d_i、链级字段及成本只计一次，覆盖 K=1/2、on/off 和一般独立评分/零奖励/未评分回填。通过 AST 隔离完整生产类/方法，仅 mock 队列写入及未启用的 score/teacher/multimodal runtime 边界；不宣称启动了 Ray/TQ 服务。将同一测试加载的 TQ 源码只读替换成旧 `c30d0a172` 后，得到预期的 3 failed、3 passed；当前修复下 6 passed，确认不是仅测试上游奖励赋值。
- Python 环境由 `uv` 单独创建，torch 为 CPU wheel，限制 OMP/MKL 单线程；没有使用 GPU 或远程训练资源。相关测试与 lint 最终结果在 PR 描述记录。
- 仓库全局 pre-commit 的 docs 时间、license、test layout 检查存在与本改动无关的基线失败；逐项路径和命令记录在 PR 描述，不修改无关文件来掩盖问题。目标分支的现有 CPU workflow 仅匹配 main/v0.*，不会自动跑此插件测试；应由维护者的 CPU 环境运行上述命令，不能将“没有 checks”视为已通过。

## 人工合入门槛

本 PR 先以 Draft 提交，暂不请求合并。仓库 owner 是人工提交责任人；owner 尚需逐行审阅全部改动，并亲自在 CPU 环境运行上述测试命令及 pre-commit。AI worker 的测试不替代人工测试，也不自动授权合并。

## 本次验证结果与文件清单

- 上述八个插件测试文件（558 项）与核心 `tests/trainer/ppo/test_core_algos_on_cpu.py`（23 项）按此顺序联合运行：581 passed（62.12s）。覆盖 alpha=0/0.5/1/2 × K=1/2 × on/off 的 worker baseline→ASR→TQ→真实 ReMax estimator 回归、非零 baseline 手算及日志均值、配置校验，保留独立冻结 helper/真实空段 scorer/错误/deadline 校验。
- 永久混合 batch 回归：同一 batch 包含一个 K=1 父样本与一个 K=2 父样本（三段），经生产 worker→ASR→TQ 序列化后加入 padding，再执行生产 `compute_advantage_for_multi_trajectories → compute_advantage → ReMax estimator`，覆盖 alpha=0/0.5/1/2。断言 baseline 精确为 `[b, alpha*b, alpha*b]`，所有有效 token 的 advantage 分别为 G-b 和 alpha*(G-b)+beta*d_i，padding 为零，防止跨父样本广播或缩放串用。为隔离 CPU 环境缺少 peft 的重型导入，两个 dispatcher 从生产源码 AST 原样加载；DataProto、TensorDict 与 estimator 使用实际实现，未启动 Ray/TQ 服务。
- 核心 CPU 回归单独运行命令：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q tests/trainer/ppo/test_core_algos_on_cpu.py`；本轮已纳入上述联合命令，不涉及 GPU 训练。新混合 batch 用例单独执行亦为 4 passed（6.91s）。
- rs6 生产方法只读对照：8 passed；两份原 helper 数值对照：共 300 组完全一致。
- 改动 Python 文件的 ruff、ruff-format、mypy 均通过；git diff --check 通过。完整 pre-commit 已执行，但 docs 时间、license、test layout 的全仓检查存在基线失败；naming 检查还扫入本地 .venv 的第三方 ray 文件。
- 额外尝试 test_adapter.py：12 项通过，1 项 vLLM 依赖测试未纳入纯 CPU 命令，TransferQueue/trainer 集成导入因当前隔离环境缺 peft 中断；不将这些未完成项目计为通过，也不修改无关 trainer 代码。

改动文件（相对仓库根目录）：

| 文件 | 用途 |
| --- | --- |
| plugins/phimm/src/recipe/phimm/agentic/segment_cf.py | 配置校验和反事实打分 |
| plugins/phimm/src/recipe/phimm/agentic/agent_loop.py | baseline 原始响应、alpha 同步缩放及逐段奖励/advantage 指标 |
| plugins/phimm/src/recipe/phimm/agentic/scoring.py | d_i 方差及成本求和 |
| plugins/phimm/src/recipe/phimm/main_asr_remax.py | 入口 fail-fast |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/base.yaml | 默认关闭的正式配置 |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf.yaml | A1 示例 |
| plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx.yaml | N1 示例 |
| plugins/phimm/tests/test_segment_cf.py | 手算、契约、独立 frozen 对照与打分错误/deadline |
| plugins/phimm/tests/test_agent_loop.py | 隔离 worker 调度边界，保留生产 baseline 准备逻辑 |
| plugins/phimm/tests/test_segment_cf_tq.py | ASRWorker→ASR→TQ→TensorDict→ReMax 及通用逐段奖励回归 |
| plugins/phimm/tests/fixtures/segcf_c0718b9d1_agent_loop.txt | rs6 已使用的原实现快照 |
| plugins/phimm/tests/fixtures/segcf_c0718b9d1_segment_cf.txt | 独立历史 helper，校验 SHA256 |
| verl/trainer/ppo/v1/agent_loop_tq.py | 通用已评分输出保护，仅回填 None |
| plugins/phimm/tests/test_native_recipe.py | resolved 配置完整 diff 测试 |
| plugins/phimm/SEGMENT_CREDIT.md | 中文方法、配置、差异与验证报告 |
| plugins/phimm/README.md | 文档入口 |

## K1 显式开关（2026-12-19，PST）

新增 `asr.segment_cf.apply_to_single_segment`，默认 `false`，保持 N0–N3 和既有 K1 的 reward、baseline、输出字段不变；仅在 `segment_cf.enable=true` 且本开关为 `true` 时应用 K1 反事实奖励。旧的 `single_segment=true` 仍拒绝，并提示使用新开关。

设 K1 的 sampled 整链分数为 `R_s`，固定 greedy 整链重新打分值为 `R_g`。唯一一段替换后就是 sampled 整链，因此 `d_1 = R_s - R_g`，reward 为 `alpha*R_s + beta*d_1`。为准确实现 ReMax advantage `=(alpha+beta)*(R_s-R_g)`，开关开启的 K1 使用 `alpha*R_g` 作为 baseline。`asr_vote` 首次收集 greedy 时的 `score=0` 可能只是 sentinel，不能冒充这里的 `R_g`：实现保留原始 greedy measurement，额外对 greedy 整链打分一次并保存真实 `R_g`，随后复用 sampled 的已有分数，不再额外重打 sampled。额外 scorer 调用数为 1，耗时记录到既有 segcf 成本字段；超时仍为调用返回后的协作式检查，不能强杀正在执行的 scorer。

K6 的现有行为不变，baseline 仍按原收集值 `b` 乘 `alpha`，不是将 K6 baseline 改为重新打分的 `R_g`。验证阶段始终不应用本开关；功能整体关闭时也不产生新字段或额外打分。上述纯 outcome advantage 公式以前提 `algorithm.use_kl_in_reward=false` 为准。

N4（`alpha=0.5,beta=1`）与 N5（`alpha=1,beta=2`）均打开开关后，在同样本、同输出下，所有 K1/K6 的 reward、baseline、纯 ReMax advantage 都是 N5=N4×2；N4/N5 的 K1 系数分别为 1.5/3。N0–N3 保持关闭，K1 系数仍为原来的 1；与旧组比较同时改变 K1 处理，其中 legacy baseline 与真实 `R_g` 的区别也必须披露，不能声称只有多段奖励系数变化。Adam 更新、KL 正则和训练轨迹不保证整体等比。

```yaml
asr:
  segment_cf:
    enable: true
    alpha: 0.5
    beta: 1.0
    apply_to_single_segment: true
```

上文历史章节中“K1始终不变”的描述仅适用于默认关闭该新开关的原行为。

本次开关回归包含 K1 on/off 的 reward、baseline、TQ 后的 ReMax advantage、验证期旁路、scorer 错误与协作式 deadline，以及同一 K1/K6 混合 batch 经生产 dispatcher 后的 N5=N4×2 数值检查。PR #23 改变 `_run_prompt` 返回协议后，原奖励测试夹具同步改用生产并发任务收集，不筛除原 21 项用例。

K1 的 fixed-greedy 重打分由同一 parent 的全部 sampled sessions 共享，仅在 `session_id=0` 的输出上记录一次额外调用和耗时，其余 session 的这两个成本字段为零；直接调用未提供 session_id 时按单 session 记账。K6 仍记录每个 sampled session 自己的 replacement 成本。永久回归以真实 `asr_vote`、`n=3/8` 经生产并发调度和 TQ 后处理，核验实际 scorer 调用为 `n+2`、新增成本 sum 为 1 且耗时 sum 不乘 n，所有 session 的真实 `R_g` baseline 不变。
