# OPD2b B1/B2（2026-12-21 PST）

base commit：`bf12058922bf5e5fa2540bc0a2ec824241f677a7`，即当时最新 `origin/boren/main_2611_dev`，包含 PR #57 和 #64。不从 M1 分支整体 cherry-pick。

两组使用相同代码、org + sc23 数据及 A1 的 quota，`training_source=none`，原 ReMax greedy baseline，`merge=false`，1×8，426 步，每步一次 actor 更新，lr=2.4e-6，GSPO，n=16，response 上限 768。B1 设置 `asr.advantage_floor=-0.5`，B2 为 `null`；除此之外仅 run 身份和输出路径不同。

## 必需的最小前置

| 改动 | 原因 | 和 A1 的实现差异 |
|---|---|---|
| `full_batch_actor_update` | 父行展开后的物理片数可变，固定 mini-batch 会产生多次更新 | 保留 A1 的 DP 对齐、一次 full-batch 更新及非 padding 样本分母；不搬 curriculum/reset 验证 |
| `training_response_mask` | 保留 A1 的训练正文 mask，避免 yaml 配置静默失效 | header 解析与 A1 相同；沿用 trainer 侧全空正文拒绝，不增加 FSDP 引擎的第二道空 loss 检查 |
| cap768 看门狗 | 沿用原停止规则，不改奖励 | 和 A1 同为每步 cap768 片数严格大于 10 连续 10 步后保存并停止；不支持恢复 initial streak，新 run 从 0 起；新增只读比例指标 |
| `advantage_floor` | B1 仅截负侧，B2 关闭 | 新增默认 `null` 的 ASR 局部后处理，仅改有效非 padding 正文 token 的 advantages，不改 reward、returns 或 greedy baseline |

所有行为默认关闭，仅 B1/B2 配置开启必需项。`asr.advantage_monitor` 默认关闭，在两组均开启以记录真实 greedy 优势，关闭 cap 不关闭统计。没有搬 `group_mean`、loopguard reward、curriculum 或 dataloader reset。

## 指标语义

`asr_adv/before_*` 和 `after_*` 的正/负/零比例按有效正文 token 计权；`clipped_fraction` 是 cap 前严格小于 −0.5 的有效 token 数除以有效 token 总数，排除等于 −0.5 的值、header 和 padding。B2 仍报真实优势比例，截断比例为 0。非有限有效优势 fail-closed，不允许 cap 隐藏异常。

重复检测使用完整生成 token IDs（含 EOS/header），5-gram 重复率为 `1 - unique/total`，严格大于 0.5 算高重复；这不等于冻结终评的离线 rep5。看门狗停止后不续跑。

## 比较边界与缓存

PR #64 修复 GDN 打包串扰；PR #57 使 `merge=false` 时 rollout 的 `in_proj_qkv` LoRA 生效，而 A1/F6/M1 的旧代码没有该行为。B1/B2 首次运行必须使用带本次代码标识的新 `VLLM_CACHE_ROOT`，不能复用旧 torch.compile 缓存。B1/B2 是 cap 单因素对照；和 A1/F6/M1 差代码、上下文、基线或 cap 等多项，只能作参照。终评使用合并后的模型和冻结 E7。

## 验证

`PYTHONPATH=plugins/phimm/src:. python -m pytest -q plugins/phimm/tests/test_b1_training_controls.py plugins/phimm/tests/test_format_mask.py`

CPU 测试使用真实生产函数与调度方法的 AST，隔离 GPU/Ray 导入，不代替远程真实采样行 prompt dry-run 或实际训练第一步的 cap 验证。完整实验报告写入 `asr-exp-results/opd-2b/runs/rl-sc23/b1/`。
