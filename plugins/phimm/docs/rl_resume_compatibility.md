# RL v2 兼容开关

Last updated: 12/19/2026（PST）

正文 mask 默认关闭，现有 main 的训练和验证行为不变。设置 `+opd.mask_format_tokens=true` 后，训练回复开头的语言与格式头不参与 policy loss；验证仍保留完整 response mask。`opd.format_header_regex` 可覆盖匹配模式。算法沿用候选 RL v2 `728c83309`，最多扫描 64 个 token，并将跨越 header/body 边界的 token 整体 mask，同时记录 `asr_format_len` 和 `asr_format_leftover`。此功能不恢复 teacher scoring 或蒸馏实现。

S1 还须显式设置 `actor_rollout_ref.model.lora.merge=true`，因为当前 `opt_base` 默认值与历史 RL v2 不同。

`asr.reset_dataloader_on_resume=false` 保留原来的完整数据状态恢复。切换训练数据时，可在同步 ASR Azure 任务中设置此开关为 `true`，并显式指定 `trainer.resume_mode=resume_path` 和 `az://.../global_step_200`；此时仍调用完整 actor checkpoint 恢复（model、optimizer、extra 中的 scheduler/RNG），但跳过旧 `data.pt`。不支持异步任务或隐式 auto 恢复，避免旧 TransferQueue 中的 org 样本进入新课程。

F3 的 scheduler 总训练步数仍设为 426，而不是 226；恢复 global step 200 后更新 226 步。启动时必须核验实际加载的 lr、scheduler last_epoch 和 checkpoint extra 状态，不能仅凭模型权重加载成功判断恢复正确。新数据集从新游标起步，`ASR_RESUME_STATE` 记录 `dataloader_state_restored=false`。

测试：`uv run --no-project --with pytest pytest -q plugins/phimm/tests/test_format_mask.py plugins/phimm/tests/test_asr_resume.py`。这些 CPU 测试不启动 Ray、不访问远程数据，也不能替代真实 checkpoint 的启动核验。
