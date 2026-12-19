# v2d_eurs 无损提速

Last updated: 12/19/2026

归属：研究线 `v2d-eurs-efficiency`。本文时间均为西雅图时间（PST），收益口径为 `1 − B/A`。

## 当前默认配置（2026-12-19 收尾）

主人于 2026-12-19 14:36 PST 批准：`opt_base.yaml` 和 `remax_2611s3a_org_sc23_v2d_eurs_fast.yaml` 均设置 `actor_rollout_ref.model.lora.merge=false`，其他 P3-A 设置不变；`earnings/prompt_ctx/gspo_base.yaml` 恢复继承 `opt_base`，让普通 `v2d_eurs` 及同族配置默认提速。本次基于 `origin/boren/main_2611_dev` 的 `d7562143840bb6a095a4aa114326139e558b777e`，直接提交并非 force-push，不开 PR。

推荐关闭 merge：`merge=true` 在 seed42 / seed1000 / seed2000 下的终点 OpenLong 收益（`1 − B/A`）分别为 −0.61% / −3.64% / −0.79%；关闭 merge 的消融为 +0.22%。该单项消融基本消除了 seed1000 的退化，而其他提速项仍保留。消融普通训练步约 28.5 s，原配置为 49.22 s，速度收益 `1 − 28.5/49.22 ≈ 42.1%`，不沿用 merge=true 的约 25 s 作为当前推荐值。数据来源为研究线报告 `/home/boren/code/asr-exp-results/v2d-eurs-efficiency/report.md` 的 Phase 3–5；这些是已完成实验的结果，不是本次重新开训测量。

以下表格是新的共用默认值；显式 fast 配方保留同样的提速 key：

| key | 12-18 回退后 | 12-19 推荐默认值 |
|---|---|---|
| `actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode` | 0 | 3 |
| `actor_rollout_ref.rollout.max_num_seqs` | 32 | 128 |
| `actor_rollout_ref.rollout.max_num_batched_tokens` | `max_num_seqs × max_model_length` | `32 × max_model_length`（4864 时为 155648，数值不变） |
| `actor_rollout_ref.model.lora.merge` | false | false（不启用 merge） |
| `actor_rollout_ref.actor.fsdp_config.param_offload` / `optimizer_offload` | true / true | false / false |
| `actor_rollout_ref.ref.fsdp_config.param_offload` | true | false |
| `data.val_batch_size` | 256 | 512 |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES` / `VERL_FUSE_OLD_LOG_PROB_REF` / `ASR_PREPROCESS_CACHE` | 未设置 | `'1'` |

恢复 `gspo_base → opt_base → base` 会影响更新代码后新启动的后代配方；直接继承 `opt_base` 的配方也默认关闭 merge。未修改 `base.yaml`，未修改、停止、重启任何训练 job 或 pool，也未向运行节点同步代码。普通 `v2d_eurs` 的 `trainer.test_freq=200` 保持不变，fast 仍为 400；`max_num_batched_tokens` 仍为 155648。12-18 回退是归因实验期间的临时决定，现由上述 no-merge 结论替代，历史见 [12-18 回退审计](v2d-eurs-opt-base-rollback-20261218.md)。

完整逐 key 核对、启动覆盖的处理方式和只读运行清单见 [12-19 收尾审计](v2d-eurs-nomerge-finalization-20261219.md)。这次直接对同一 base 和真实 no-merge effective config 核对，不删除 schema 字段来伪造一致。

单独关闭某项时在命令行覆盖，例如 `actor_rollout_ref.actor.fsdp_config.param_offload=true` 或 `"ray_kwargs.ray_init.runtime_env.env_vars.ASR_PREPROCESS_CACHE='0'"`。

下文为 PR #23 合入时的历史记录；其中 merge=true 和约 25 s 的测量不代表当前推荐配置。

## 来源与边界

目标为 `boren/main_2611_dev`，base commit 为 `8fedcb1e36bdacabdda7d34fd783232f833bacd7`。只读来源为 `exp/v2d-eurs-efficiency` 的 P3-A run `v2deff_p3a_20261217`，代码固定在 `feead18336da305ca17639e3a1b7eb56bbfb8f07`。实验原始报告为 `/home/boren/code/asr-exp-results/v2d-eurs-efficiency/report.md`。

准确率验证 P3-A 进行中，预计 12-18 00:50 PST 完成，评测后再合。前 50 步训练指标接近不代表 OpenLong 已通过非劣验证；合并还需主人明确授权。

| 项 | 来源 commit | P3-A 与 fast 配方的共同设置及代码路径 |
|---|---|---|
| G | `904ab64e6` | ReMax 训练默认并发，无开关；`ASRWorker._run_prompt` 同时发起 greedy/sample，各 sampled 在打分前等待同一 greedy 结果 |
| B1 | base 已有 | `actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode=3`，compile + CUDA graph |
| B2 | base 已有 | `actor_rollout_ref.rollout.max_num_seqs=128`；`max_num_batched_tokens=155648` 固定，避免联动放大导致 compile warmup OOM |
| C | base 已有 | `actor_rollout_ref.model.lora.merge=true`；沿用既有 merge/整模同步路径 |
| E | base 已有 | actor `param_offload=false`、`optimizer_offload=false`；ref `param_offload=false` |
| 验证 | base 已有 | `data.val_batch_size=512`、`trainer.test_freq=400` |
| cleanup | `0db2dd788` | `VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES='1'`；只影响同步前后两处 `aggressive_empty_cache` 的轮数，每轮仍做 GC/empty_cache/synchronize |
| fuse | `91fbabc02` | `VERL_FUSE_OLD_LOG_PROB_REF='1'`；`PPOTrainer._compute_old_and_ref_log_prob` → `ActorRolloutRefWorker.compute_log_prob_and_ref`，同一批数据依次进行 actor 与关闭 LoRA 的 ref forward |
| preprocess cache | `9ad7e1a8a` | `ASR_PREPROCESS_CACHE='1'`；`ASRAgentLoop.generate_row` → `_audio_source_key`/`_shared`/`_copy_features`，共享确定性音频和同 prompt 特征，每个请求复制自己的 tensor；增强和内联音频不共享 |

`_shared`、`_copy_features`、`_greedy_fields` 和 fuse worker/trainer 方法保留 P3-A 对应实现。greedy 调度按主人 2026-12-17 新要求与 P3-A 有明确差异：移除 `_concurrent_greedy` 开关 helper 和旧串行分支，不再覆盖 `_run_agent_loop`，sampled 统一使用框架原 registry/trace 路径；ASR 在内部评分前 resolve greedy，其他注册 agent 在 `_agent_loop_postprocess` 评分前取得 baseline。greedy 失败立即取消并收齐 sampled，再标记 TransferQueue failure 并抛错；单条 sample 取消不会取消其他 sample 共用的 greedy，整个 prompt 取消同样收齐子任务后标记 failure。

`generate_row` 保留缓存关闭时不构造 key、不复制 tensor 的保护。review 修复后的 `_audio_source_key` 是额外安全差异：沿 loader 的 `parse_audio_spec` / `audio_spec_source` 路径逐层检查，任意嵌套 JSON 源出现增强字段即不缓存，避免 P3-A 来源快照中只检查外层导致随机增强共享的问题。

针对 P3-A 的 `effective-config.yaml`，其余性能设置、三个字符串环境变量、三个 `*_max_token_len_per_gpu=4864` 与 `save_freq=100` 一致；greedy 由显式开启改为全局默认并发。原 `remax_2611s3a_org_sc23_v2d_eurs.yaml` 文件与 base 字节一致，但其继承的 base 也已移除 greedy 开关，因此新开的 ReMax run 同样默认并发。

排除 fp8、MTP、`separate_async`、`colocate_async` 及 `NGramHistoryPerReqLogitsProcessor` 修复、`gc.freeze`、所有新增 trace/phase timing/checkpoint timing。`VERL_WEIGHT_SYNC_EMPTY_CACHE_GC` 也不引入，始终保留 GC，与 P3-A 未设置该变量时相同；删除 profiling 曾额外插入的同步计时边界。原有 async 路径和 ngram processor 沿用 base。

实验元数据差异：fast 配方使用自己的 experiment name，继承原配方的训练总预算；P3-A 的 1367 步截断属于实验启动覆盖，复现时显式传入下方两个参数。fast 配方不带 P3-A 的 `ASR_GEN_TRACE_DIR`、`VERL_WEIGHT_SYNC_TIMING=all` 或 `disable_log_stats=false` 等剖析设置。

## 使用

在已同步代码、依赖和模型的既有环境中，按原提交方式选择新配方：

```bash
python plugins/phimm/submit.py \
  --submission-id YOUR_UNIQUE_RUN_ID \
  --config-path config/v2611_dev/earnings/prompt_ctx \
  --config-name remax_2611s3a_org_sc23_v2d_eurs_fast
```

如需与 P3-A 保持相同 1367 步截断，在命令末尾添加 `trainer.total_training_steps=1367 asr.expected_training_steps=1367`。提交脚本把配方交给 `recipe.phimm.main_asr_remax`，`prepare_ray_env`/`run_ppo` 将配方的 `ray_kwargs.ray_init.runtime_env.env_vars` 送到 TaskRunner 和 Ray worker；三个开关已经是字符串 `'1'`，无需额外 shell export，避免 Hydra 将 `1` 解析为 int 后被 Ray 拒绝。

cleanup、fuse、preprocess cache 三项仍为默认关闭：未设置环境变量时 cleanup 保持三轮、old/ref 分开调用、音频各请求独立处理。ReMax greedy 则对所有配方默认并发，没有开关、串行分支或 trace 例外。fuse 还要求 reference 是关闭 LoRA 的 actor，且不使用 rollout-correction bypass，否则回退原路径。使用原配方可不启用其余提速组合，但仍默认并发 greedy；仅关闭某项环境变量时使用 `ray_kwargs.ray_init.runtime_env.env_vars.ASR_PREPROCESS_CACHE='0'` 等覆盖（shell 命令中应保护引号，例如 `"ray_kwargs.ray_init.runtime_env.env_vars.ASR_PREPROCESS_CACHE='0'"`）。

## 默认 ReMax 并发的影响范围

只影响更新代码后新启动的 ReMax 训练 run，在跑的训练不变；验证与非 ReMax estimator 保持原路径。仓库逐一 Hydra compose 的 265 个 ReMax 配置中，224 个默认为训练/复用 base，41 个默认为 val_only；完整逐文件清单见 [ReMax 配方影响清单](v2d-eurs-remax-recipes.md)。生产串行路径已删除，测试保留串行参照并对多段 prompt_ctx、segcf alpha/beta 非默认值的输出、greedy 字段、reward_baselines、segcf_d 及全部诊断逐字段比较；只将 segcf 观测计时冻结以比较确定性数值。

## 速度与训练数值

以下为报告中的测量值，不是在本 PR 中重新训练。普通步为第 2–50 步均值；Phase 2b 去掉第 25、50 步 checkpoint 保存。

| 叠加项 | 每步秒数 A → B | 本项收益 `1−B/A` | 相对 49.22 s 累计收益 |
|---|---:|---:|---:|
| G | 49.22 → 44.49 | 9.6% | 9.6% |
| + B1 | 44.49 → 36.93 | 17.0% | 25.0% |
| + B2 | 36.93 → 35.13 | 4.9% | 28.6% |
| + C | 35.13 → 31.60 | 10.0% | 35.8% |
| + E（Phase 1 最佳） | 31.60 → 27.16 | 14.1% | 44.8% |
| + cleanup/fuse/cache（Phase 2b） | 27.16 → 24.73 | 8.9% | 49.8% |

Phase 2b 三项为一起测量，不把联合收益冒充各项独立归因。Phase 2b 的 gen 为 8.28 → 7.26 s，update_weights 为 6.31 → 5.62 s，old_log_prob + ref 为 6.12 → 5.30 s。验证批量调整收益不计入普通步表。

| 前 50 步均值 | P0 基线 | Phase 1 G+B1+B2+C+E | Phase 2b 三项叠加 |
|---|---:|---:|---:|
| reward | −0.01166 | −0.01262 | −0.01118 |
| actor/ppo_kl | −0.000913 | −0.001547 | −0.00175 |
| clipfrac | 0.4890 | 0.4839 | 0.4847 |
| training/rollout_probs_diff_mean | 0.02284 | 0.02313 | 0.0237 |
| IS 截断（高） | 0.07926% | 0.08227% | 0.091% |
| response 长度 | 48.0 | 48.24 | 48.1 |

对应 run 分别为 `v2deff_p0_base_20261216b`、`v2deff_p1_g_b1_b2_c_e_20261217b` 和 `v2deff_p2b_uwr1_fuse_pc_20261217b`。这是训练短跑的对照，含并发调度带来的 run 间波动，不能宣称逐 token 完全一致或准确率已经无损。

真实 LoRA/TransferQueue/FSDP 的 GPU 端等价证据采用 P3-A（`v2deff_p3a_20261217`）前 50 步与 `v2deff_p2b_uwr1_fuse_pc_20261217b` 的 reward、ppo_kl、clipfrac、rollout_probs_diff 和 IS 截断指标对照，属于训练集成的经验验证，不能由 fake actor 单测代替。截至 2026-12-17 14:42 PST，本地只读 P3-A `job.log` 快照仅到第 8 步，尚无完整前 50 步汇总；该项对照待补齐，本文已有三列表格只包含 P0、Phase 1 和 Phase 2b，不冒充 P3-A 的数值。

## 回归与 CI

新增 CI `.github/workflows/asr_speedup_cpu.yml` 在目标 `boren/main_2611_dev` PR 上运行既有 agent-loop、native recipe、submit、context 和 engine-worker 测试，以及并发 greedy、segcf、缓存、fuse、cleanup 回归。fuse 测试使用 fake actor 比较输入相关的 policy/ref log-softmax 与分开调用，严格 `rtol=0, atol=0`，仅验证 CPU 控制流和数据拼接，未覆盖真实 LoRA/TransferQueue/FSDP 集成；缓存测试覆盖九请求合并、失败重试、输出 tensor 隔离、关闭时不共享及 snr/reverb/采样范围独立处理。新增回归保留真实 `load_audio` 的递归路径，仅替换文件读取和增强 draw，覆盖开关两侧、dict/JSON 字符串外壳、一层/三层嵌套的 snr/reverb/atempo，验证九请求各有独立 draw；另覆盖确定性嵌套源仍可缓存及非法内层源禁缓存。

本地同一测试集结果：485 passed，0 skipped，耗时 64.01 s，CPU torch 2.11.0 / tensordict 0.10.0 / transformers 5.3.0。未启动 GPU 训练，也未操作任何 pool 或 job。

```bash
PYTHONPATH=plugins/phimm/src:plugins/qwen35_audio/src:. .venv/bin/python -m pytest -q \
  plugins/phimm/tests/test_agent_loop.py plugins/phimm/tests/test_concurrent_greedy.py \
  plugins/phimm/tests/test_preprocess_cache.py plugins/phimm/tests/test_native_recipe.py \
  plugins/phimm/tests/test_submit.py plugins/phimm/tests/test_context_prompt.py \
  plugins/phimm/tests/test_segment_cf.py \
  tests/workers/test_fused_log_prob_ref_on_cpu.py tests/workers/test_weight_sync_cleanup_on_cpu.py \
  tests/workers/test_engine_workers_mini_batch_trace_on_cpu.py
```

全局 pre-commit 的既有阻塞包括五份旧文档缺少 `Last updated`、既有 `.github/skills/ppt-master` Python 文件缺少 license，以及既有 `tests/skills`/`tests/recipe` 目录不在允许列表。本 PR 不扩大到这些文件；本次文件的格式、类型、配置生成等检查单独运行并在 PR 记录。

## 暂不纳入的通用与兼容性修复

| commit | 一句话说明 |
|---|---|
| `31a501e2f` | fp8 refit 查找 vLLM 模块前先应用 `hf_to_vllm_mapper`，避免把 bf16 权重直接写入未正确识别的 fp8 参数 |
| `f7bbd522a` | online block fp8 下 Gated-DeltaNet 的 `in_proj_b`/`in_proj_a` 保持 bf16，避免小 shard 的 scale 越界 |
| `01095a62c` | 为 fp8 ignored_layers 补充去掉 `language_model.` 前缀的名称，使实际 layer prefix 能匹配 |
| `351db475d` | 分配 CUDA IPC 权重同步 bucket 时临时关闭 expandable segments，规避受限环境中的 `pidfd_getfd` EPERM |
| `3e3c3d875` | 为音频模型补充 MTP drafter 所需的 `image_token_index` 元数据，指向 audio placeholder |
| `00d82a58b` | async partial-rollout 续写保留 ngram 历史；依赖 `NGramHistoryPerReqLogitsProcessor`，按范围排除 |

以上修复均未 cherry-pick；是否单独提交由主人决定。
