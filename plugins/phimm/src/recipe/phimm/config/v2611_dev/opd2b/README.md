# OPD2b B2

Last updated: 2026-12-22 PST

`v2611_dev/opd2b/rl_sc23_b2` 复现 `opd2b_rl_sc23_b2_20261221_1640`：org + sc23、27690 父行、batch65、n16、426 步、lr=2.4e-6、GSPO、原 ReMax greedy baseline、`merge=false`，训练不注入前文，验证使用生成前文。训练 dump 与原 run 的实际覆盖一致，设为 `null`。

| 保留项 | B2 复现所需的行为 |
|---|---|
| `asr.full_batch_actor_update` | 父行展开后的物理片数可变；只补齐到 DP 倍数，每步一次 actor 更新，loss 分母排除 synthetic padding。去掉会改变 mini-batch 划分、更新次数与梯度。 |
| `opd.mask_format_tokens` | 训练只计算正文 token，header 与正文混合的边界 token 整体排除；验证保留原 mask。去掉会改变 GSPO、KL 和 entropy。 |

正文 mask 复用 base 中已有的 `distill.format_header_split` 和 `agent_loop`，删除重复的 `training_response_mask`；B2 使用的 regex 和边界 token 语义相同。上述开关的默认行为保持不变。B2 所用模型、数据源、quota、奖励、优化器和验证配置一并保留。

base `7a98efdf73ca394141c871c71dc028f362ca61c6` 的 `opt_speed` 改为 LoRA merge=true 且 target 排除 in_proj_qkv；B2 显式锁定原 merge=false、含 in_proj_qkv 的完整 target、rank320、alpha640 和 exclude，避免继承新默认改变实验。

负侧 advantage cap、优势统计、cap768 看门狗及其重复率监控、B1 配方已移除；B2 未使用负侧 cap，看门狗在原 B2 全程未触发，这些代码不参与正常训练结果。没有新增 B3 配方或训练前文逻辑。

PR #57 和 #64 已在 base 中，包含 rollout LoRA 语义及 GDN 修复。首次回放应使用包含新代码标识的独立 `VLLM_CACHE_ROOT`。B2 与 A1/F6/M1 有多项差异，不能据此作单因素比较。

相关单测：

```bash
PYTHONPATH=plugins/phimm/src:. python -m pytest -q plugins/phimm/tests/test_b2_training_controls.py plugins/phimm/tests/test_distill.py tests/trainer/test_multi_trajectories_advantage_on_cpu.py
```

full-batch 单测调用生产调度方法并隔离 GPU/Ray 导入；它不替代远程 1×8 GPU 回放。原始 effective config 与训练指标保存在 `asr-exp-results/opd-2b/runs/rl-sc23/b1/`。
