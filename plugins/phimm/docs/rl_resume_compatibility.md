# RL v2 兼容开关

Last updated: 12/19/2026（PST）

正文 mask 默认关闭，现有 main 的训练和验证行为不变。设置 `+opd.mask_format_tokens=true` 后，训练回复开头的语言与格式头不参与 policy loss；验证仍保留完整 response mask。`opd.format_header_regex` 可覆盖匹配模式。算法沿用候选 RL v2 `728c83309`，最多扫描 64 个 token，并将跨越 header/body 边界的 token 整体 mask，同时记录 `asr_format_len` 和 `asr_format_leftover`。此功能不恢复 teacher scoring 或蒸馏实现。

S1 还须显式设置 `actor_rollout_ref.model.lora.merge=true`，因为当前 `opt_base` 默认值与历史 RL v2 不同。

`asr.reset_dataloader_on_resume=false` 保留原来的完整数据状态恢复。切换训练数据时，可在同步 ASR Azure 任务中设置此开关为 `true`，并显式指定 `trainer.resume_mode=resume_path` 和 `az://.../global_step_200`；此时仍调用完整 actor checkpoint 恢复（model、optimizer、extra 中的 scheduler/RNG），但跳过旧 `data.pt`。不支持异步任务或隐式 auto 恢复，避免旧 TransferQueue 中的 org 样本进入新课程。

F3 的 scheduler 总训练步数仍设为 426，而不是 226；恢复 global step 200 后更新 226 步。启动时必须核验实际加载的 lr、scheduler last_epoch 和 checkpoint extra 状态，不能仅凭模型权重加载成功判断恢复正确。新数据集从新游标起步，`ASR_RESUME_STATE` 记录 `dataloader_state_restored=false`。

reset 启动还要求 `steps_per_epoch * trainer.total_epochs >= trainer.total_training_steps`，因为底层训练循环按绝对 global step 计算 epoch。新数据若每 epoch 226 步，目标仍是 426，就必须设置至少两个 epoch；仅恢复 step 200 并设置目标 426 不会自动延长 epoch 上限。不满足时在加载 actor 前报错，不修改 global step 或 scheduler 状态。

`asr.full_batch_actor_update=false` 默认保留现有 padding 和 mini-batch 行为。S1 与各 F 组启用 `true` 后，仅按实际 DP size padding；传入 actor 的 `mini_batch_size` 为 DP 对齐后的完整回复数，序列均值分母 `global_batch_size` 则为非 padding 的真实回复数（两者都包括 n 次采样），不再以固定 112 或父行 batch 65 切分。padding 的 loss mask 保持全零，不参与 loss 或梯度；例如 16 条真实回复在 DP=7 时补到 21 条，切分长度为 21、归一化分母仍为 16，不能缩小梯度。没有真实样本时拒绝更新。为保证每个 global step 恰好一次更新，只支持同步、无 critic、`parameter_sync_step=1`、`ppo_epochs=1`、`critic_warmup=0`；不满足则拒绝启动。token-mean 仍按原有效 token 总数归一化，不修改奖励或梯度累积算法。`asr/response_segments` 排除 synthetic padding 后统计 n 之前的实际段数，训练结束须汇报其均值、最小、最大与总量。

worker 新增 `actor/mini_batch_updates` 指标，记录实际执行的 mini-batch 循环次数；DP rank 之间取平均，不把同一次更新按 GPU 数重复相加。S1/F1/F2/F5 应累加为 426，F3 续训部分应为 226，加恢复前 200 次后累计 426；出现偏离即不能声称预算对齐。历史运行没有这个指标，不能用 scheduler 步数冒充 optimizer 更新次数。

开启正文 mask 时，如果本步所有真实回复都没有有效正文 token，driver 在进入 actor 之前报错停止，不补回任何 header token、不消耗空的 optimizer/scheduler 更新。另将 `reject_empty_loss` 传给 worker：FSDP 使用已 all-reduce 的全局有效 token 数，在每个 mini-batch 的 forward/backward 前拒绝零 token，避免部分 mini-batch 为空时产生 token-mean 的 0/0；某个 rank 本地为空、其他 rank 有正文时仍允许训练。mask 关闭或 forward-only 不启用这一检查。

测试覆盖 `test_format_mask.py`、`test_asr_resume.py` 和 `test_actor_full_batch.py`；真实 loss 数值回归需要已有 CPU PyTorch 环境。这些 CPU 测试不启动 Ray、不访问远程数据，也不能替代真实 checkpoint 的启动核验。
