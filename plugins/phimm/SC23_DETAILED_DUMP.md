# sc23 详细 rollout 诊断

`asr.detailed_rollout_dump` 在 base、S1 和 F2 配方均默认 `false`；只由诊断以及之后的 F1/F6/F7 各组配方显式打开。仅支持同步、单次 full-batch actor update、`ppo_epochs=1`、`shuffle=false`、GSPO 和未做 batch normalize 的 token TIS。默认关闭时 worker 仍只返回原 metrics，不保留额外 forward 输出。

诊断模式在正常结束和 watchdog 紧急停止两条路径都不保存 checkpoint；watchdog 仍按原阈值停止。详细 dump 的写盘或上传失败采用失败即停，不静默丢弃诊断数据；当前 writer 队列及本地保留没有新增限额，开训前必须核对磁盘余量，三步诊断还受 2 GPU·h 上限约束。尚未完成真实多 micro-batch 重排、跨 DP/TransferQueue 的远程集成验证，CPU mock 测试不能替代这项验证。

## 记录来源

- 原 `response_token_ids`、`response_mask`、rollout 和 old logprob、实际 advantage、TIS 权重从生产 TransferQueue 读取，不通过重分词近似。
- current logprob 来自实际计算 loss 的同一次 actor forward，沿 worker 的 model output 返回到 TransferQueue；不额外 forward，不更新第二次。
- `current_old_seq_ratio` 按生产 GSPO 的 masked mean log-ratio 计算，和 old/rollout 的逐 token ratio 分开保存。每步一次更新时 current/old 预期约为 1，实际值以 dump 为准。
- `outside_clip_window` 与 `clipped_branch` 分开：只有正 advantage 超上界、负 advantage 低于下界时 clipped loss 分支严格占优。不能把所有窗外样本都称作梯度为零；KL/entropy 项另论。
- `tis_weights` 保存生产实际值，`tis_truncated_token_mask` 对应安全截断 log-ratio 后超过 cap 的有效 token。
- greedy 原 token、分片文本、聚合分数和数值分项随 sample 保存。
- vLLM 当前接口不暴露 no-repeat 15-gram 的反事实采样决定，`token_changed` 每项为 `null`，明确标记未知；不能声称已知被改动 token 的数量。

旧 S1/F2 dump 只有文本和聚合 score，不能可靠重建历史逐 token 量。本开关不补造历史数据。

## 恰好三次诊断更新

`asr.diagnostic_steps` 默认 `0`，不改变现有训练。`opd2b/rl_sc23_f2_diagnostic` 从 F2 `global_step_26` 原样恢复 optimizer、scheduler 和 dataloader；保留 `trainer.total_training_steps=426`，仅执行第 27、28、29 步，随后结束。不能把总目标改成 29，以免重设 cosine horizon。

启用短诊断必须显式 resume、打开详细 dump 和 full-batch，关闭 checkpoint 保存、validation 和 dataloader reset。停止 hook 在正常 step 更新和 dump 之后执行，等待原异步 dump writer 完成。原看门狗不改；资源上限 2 GPU·h 由前台监控执行。

## 审阅与测试

AI 辅助实现，人工逐行审阅待办，保持 Draft，不合并。CPU 测试覆盖实际 fit 的 27–29 控制流、scheduler horizon 保留、worker 单次 forward 输出回传、默认关行为、padding 过滤、原 token 对齐和两种 ratio 的独立计算；不代替远程 FSDP/vLLM 集成验证。

```bash
python -m pytest plugins/phimm/tests/test_diagnostic_steps.py plugins/phimm/tests/test_rollout_dump.py plugins/phimm/tests/test_actor_full_batch.py plugins/phimm/tests/test_asr_resume.py -q
```
