# F5 full-batch 最小移植

更新时间：2026-12-19 PST。

## 代码边界

F5 从 Draft PR #49 的 `6777f77c3c75e5e00bf6f3dd681a7e5cb1113a08` 派生到独立实验分支，绝不向 PR #49 分支推送。只移植 Draft PR #51 已审实现中的 `asr.full_batch_actor_update` 及真实回复数分母修复，默认关闭；`opd_sc23_f5.yaml` 打开此开关。没有移植正文 format-header mask、reset-dataloader、loopguard 或 rollout monitor；PR #49 原有的 OPD 正文选择、teacher、KL、merge、token budget 均不变。

## 为什么退回 full-batch

仅设 `ppo_mini_batch_size=131`、`n=16` 时，PR #49 会补齐到 2,096 条回复，一步确实只有一次 mini-batch 更新，但 `global_batch_size` 也固定为 2,096。生产 `agg_loss` 的 CPU autograd 复现表明：padding 自身梯度是零，真实回复的 loss 和梯度却被乘以实际段数除以 131。92、112、131 段时比例分别为 0.702290、0.854962、1.000000；按 S1 已审计分布平均为 0.854603。因此仅调配置不满足 padding 不影响梯度，按协调者批准的条件回退。

开启 full-batch 后只向 DP size 对齐；padding 后的回复数用于 mini-batch 切分，`is_padding=false` 的真实回复数用于 sequence-mean 分母。同步训练、无 critic、`parameter_sync_step=1`、`ppo_epochs=1`、`critic_warmup=0` 是强制前提。配置里的 `ppo_mini_batch_size` 与 65 父行 batch 保持一致，实际切分由 full-batch 开关覆盖，不再使用 131 的固定补齐目标。

## 数据和更新预算

配置继承 PR #49 的 `opd2b/opd.yaml`，只将数据替换为 S1 的 org + sc23 配比及打开 full-batch。27,690 父行、65 行每步、426 步；S1 的真实段数审计是共 47,692 段，均值 111.9530516432、最小 92、最大 131。F5 尚未远程重审计或实训；不能把 S1 的数据审计和本地控制流测试写成 F5 已完成 426 次更新。

本地回归测试抽取当前分支的生产 trainer、worker、padding template、`agg_loss`，检查 DP=7/8/32 时真实 loss/梯度不随 padding 改变、padding 梯度为零，以及 426 次 worker 调用恰有 426 次 `train_batch`、每步 scheduler 只在最后一次 mini-batch 更新触发。测试没有启动分布式 GPU，不替代真实运行时累计核验。

```bash
PYTHONPATH=plugins/phimm/src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/pr16-review-venv/bin/python -m pytest -q plugins/phimm/tests/test_opd_sc23_full_batch.py
```

2026-12-19 19:43 PST：38 项测试通过。定向 pre-commit 的 ruff、ruff-format、mypy、配置生成、docstring、device API、DataProto、命名及 compileall 均通过；全仓检查 `check-docs-time-info`、`check-license`、`validate-structure` 因无关存量文件失败，本次没有修改这些文件，提交时仅跳过这三项。最初 ruff 的一行过长由 ruff-format 展开后复跑通过。

F5 排在 S1/F1/F3/F2 之后，必须先完成增量审阅及入场检查。训练时仍须落实逐步 cap768/5-gram 的外部监控和看门狗；本最小移植不声称已经实现该运行阶段。F5 只和 S1 作实验比较，OPD v3@426 仅为参考，不能声称相对 OPD v3 是单因素比较。

## 增量复审修复

2026-12-19 20:20 PST：根据增量审阅补回 #51 的全局空 loss 防护，仅在 full-batch 开关打开时启用。trainer 按 `is_padding` 排除空位后汇总真实回复的 `response_mask`，全局无有效 token 时在 actor 更新前报错；同时下发 `reject_empty_loss`，FSDP 在 DP all_reduce 后二次检查，防止 token-mean 的零分母及没有正文的空更新。单个 rank 或 micro-batch 的 mask 全零不等于全局为空，不能据此拒绝有效的分布式更新。没有新增正文 mask 或 reset-dataloader。

回归测试现为61项，通过生产 `agg_loss` 覆盖16条真实回复、DP=32的 padding-only rank、随机 loss、不等长回复和部分真实全零 mask；未 padding 的参考也显式使用相同真实回复数分母，避免把“真实但零 token”与 padding 混为一谈。worker 测试改用真实 `TensorDict` 和生产 `tu.make_iterator`，不再以固定长度 iterator stub 证明切分；scheduler 标志逐次断言。新增生产 `fit` 控制流测试，用27,690行、65行/步的实际 CPU DataLoader 推进1–426，检查恰好426次 actor 调用及100/200/300/400/426的保存与验证。模型训练、GPU分布式通信仍为隔离的替身，CPU测试不能冒充F5实训。

本轮通用代码和测试单独提交，不改F5数据YAML；本说明另作独立文档提交。定向 pre-commit 的所有适用代码检查通过，仍只有上一节相同的三项全仓存量检查失败，提交时仅跳过这三项；人工逐行审阅仍待办，F5须通过增量复审才能开训。
