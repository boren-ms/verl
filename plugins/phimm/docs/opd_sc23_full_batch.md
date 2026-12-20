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
