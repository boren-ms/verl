# F7：只改变 GSPO 的 PG 聚合

最后更新：2026-12-19，西雅图时间 PST。

## 设计与兼容性

历史 S1（`958326259`）的 GSPO 硬编码 `seq-mean-token-mean`，不读取传入的 `loss_agg_mode`。因此仅改 YAML 不构成 PG 聚合对照。本实现新增 `actor.gspo_respect_loss_agg_mode=false`；关闭时保持原 GSPO 运算顺序与聚合，打开时才使用传入模式，不改变 ratio、clip、TIS 或 advantage。

KL 与 entropy 在生产 `verl/workers/utils/losses.py::ppo_loss` 中原本跟随 `actor.loss_agg_mode`。为隔离 PG，新增可选 `actor.regularization_loss_agg_mode=null`；默认仍跟随原设置，F7 显式固定为 S1 的 `seq-mean-token-mean`。S1 的 KL 系数为 `0.001`、类型为 `low_var_kl`；entropy 系数为 `0`，但仍计算 entropy 指标。两者的数值聚合都不随 F7 的 PG 模式变化。

F7 还显式固定未使用的 `critic.loss_agg_mode=seq-mean-token-mean`，避免它通过插值随 actor 变化。ReMax 不启用 critic；这个固定只是让 resolved config 不产生无关叶子差异。

| 相对 S1 的 resolved 字段 | S1 | F7 | 含义 |
| --- | --- | --- | --- |
| `actor_rollout_ref.actor.gspo_respect_loss_agg_mode` | false | true | 使下一行真正作用于 PG |
| `actor_rollout_ref.actor.loss_agg_mode` | seq-mean-token-mean | token-mean | 唯一训练目标语义变化 |
| `actor_rollout_ref.actor.regularization_loss_agg_mode` | null，实际为 seq-mean-token-mean | seq-mean-token-mean | 固定 KL/entropy 实际行为，不新增语义变化 |
| `asr.detailed_rollout_dump` | false | true | 经审阅后启用观测字段，不改变训练目标 |
| `trainer.experiment_name` 与其插值路径/trace 名 | S1 身份 | F7 身份 | 独立实验与输出 |

数据、配比、按段展开、奖励、优化器、scheduler、426 步 horizon、full-batch、LoRA merge、监控阈值不变。完整配置回归会将上表的显式差异恢复后，比较所有 resolved 叶子完全相同。

## CPU 小 batch 实测

两条回复有效长度为 50、768，单位正 advantage，current/old ratio 为 1，没有 TIS 缩放或 clipping；调用生产 GSPO 与生产 `agg_loss`，对逐 token logprob 求导。这里的权重是相对于 logprob 的目标函数系数，并不是实际网络参数梯度范数。

| 模式 | 50 token 回复每 token 权重 | 768 token 回复每 token 权重 | 两条回复的总权重 |
| --- | --- | --- | --- |
| 默认关，历史 sequence mean | 0.010000000000 | 0.000651041667 | 0.500000 / 0.500000 |
| 打开，token mean | 0.001222493888 | 0.001222493888 | 0.061125 / 0.938875 |

两种模式在这个单位 advantage 例子中 PG loss 都为 `-1`，但导数不同。token mean 下每 token 权重相等，而不是单个长回复 token 比短回复 token 更重；长回复总权重是短回复的 `768/50=15.36` 倍。相对历史 sequence mean，768 token 回复每 token 权重增为约 `1.87775` 倍，50 token 回复降为约 `0.122249` 倍。非均匀 advantage 的数值正确性另有回归测试，不能把这个合成实验当成真实循环回复的梯度测量。

默认关的回归使用 float32/float64、不同长度、全 padding 行、正负 advantage、超 clip 窗与 TIS 权重，对冻结的历史公式逐位比较 loss 和逐 token 梯度；生产 `ppo_loss` 的测试另外覆盖 KL/entropy 独立聚合及默认回退。

## 五项启动前检查

1. 代码检查：独立 Draft PR、人工逐行审阅待办，codex 复审通过后才可开；详细 dump 依赖 PR #59 通过，不能把 CPU mock 当成 FSDP/vLLM 集成验证。
2. 单因素检查：resolved config 全叶回归通过；仅 PG 改为 token mean，KL/entropy/critic 实际聚合保持 S1，详细 dump 属于观测差异。
3. 数值检查：默认关 loss/梯度逐位兼容、打开后非均匀 advantage 数值与 50/768 权重实测通过；真实运行继续核对每步 `actor/mini_batch_updates=1`。
4. 数据与预算检查：沿用 S1 已审计 27,690 行、47,692 段、426 步；每步段数均值 111.953、最小 92、最大 131。这里只是数据审计和目标，不表示 F7 已完成实训或 426 次更新。
5. 资源与认证检查：只在 `opd2b-sc23-s1-n1-critical` 上的 #49 复验确认结束且 8 卡无进程后使用，不能中断其他 worker；复用既有认证注入机制，只查存在性。开训后用前两步实测更新 PST ETA 与 GPU·h 投影，接近 35–40 GPU·h 先回报，原 watchdog 不改。

当前 F7 尚未提交训练；35–40 GPU·h 为主人批准的预算，不是实际用量。冻结 E7、merged HF、OpenLong/EN-LB7、paired bootstrap 和 sc23 诊断均待真实训练与评测，不产生虚构终评。

## 验证命令

```bash
PYTHONPATH="$PWD/plugins/phimm/src:$PWD" /tmp/pr16-review-venv/bin/python -m pytest tests/trainer/ppo/test_gspo_aggregation_on_cpu.py -q
```

本地 CPU 结果：20 项通过。该测试提取生产函数以隔离 GPU/import 依赖，不能替代真实分布式集成验证。

## 与已有 PR 的区别

已检索上游与 fork 的 GSPO/aggregation PR。fork PR #3 新注册 `gspo_tokmean`，本改动采用 Researcher 指定的默认关闭兼容开关，保留 `gspo` 名称并独立固定 KL/entropy；已在 PR #3 讨论中说明区别，不重复推送到该分支。本贡献由 AI 辅助，需人工逐行审阅与相关测试后才可合并。
