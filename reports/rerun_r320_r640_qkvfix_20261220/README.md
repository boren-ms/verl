# 带 #57 修复重跑 r320 / r640 确认：方案与配方（未起训练）

更新时间：2026-12-20 06:40 PST

## 结论先行

- **两个障碍都属实。** ① r640 + merge=false 会在 verl 的 `validate_config` 直接报 `lora_rank must be less than or equal to 512`（vLLM 0.24 `MaxLoRARanks` 最大 512）；② merge=true 时 verl 先在 fp32 主权重上合并，然后**显式 `.to(torch.bfloat16)`** 再下发，vLLM 服务的也是 bf16，所以“fp32 合并”只改了算术精度，最后一步 bf16 舍入仍会丢掉部分 ΔW。vLLM 也不能改用 fp32 服务。
- **推荐方案 a**：给 verl 加一个默认关闭的开关，让 vLLM 能以 adapter 方式服务 rank 640。r320 和 r640 都用 merge=false + #57。实际上不需要改 vLLM 源码：vLLM 只在 pydantic 的 `Literal` 和 argparse choices 两处卡 512，LoRA 缓冲区和 punica triton kernel 都把 rank 当普通整数处理。代码改动约 +50 行，已放在分支上，并在 vLLM 0.24.0 上跑了 CPU 测试：30 项全部通过，反向验证也有效。
- **统计上要先说清楚：** 如果“seed 噪声底约 3%”指的是换训练 seed 后 OpenLong 相对 WER 的标准差，那么不管跑 1 个还是 2 个 seed，都判定不了约 0.5% 的效应（需要每组约 565 个 seed）。本次重跑能做的是**清除混杂后确认方向是否一致**，加上**测试集抽样层面的配对 bootstrap CI**。这一点需要主人决定判定口径（见最后一节）。

## 1. 代码基线

| 项 | commit |
| --- | --- |
| `origin/boren/main_2611_dev` 最新 | `b863ebc9b`（#38） |
| PR #57 分支 `fix/qwen35-inproj-qkv-lora` 头 | `35482c93c`（4 个 commit，base 正好是 `b863ebc9b`，所以直接在它上面开分支，不需要 cherry-pick） |
| 本分支 `boren/rerun-r320-r640-pr57`（已 push，未开 PR） | `47a815cbd` rank 放宽补丁 + 测试；`e954e04d0` 两份配方 + 配方测试 |

训练应使用 `e954e04d0`。它等于 `b863ebc9b` 加上 #57，再加上本补丁。

## 2. 障碍核实

### 障碍 1：r640 + merge=false 会直接报错（属实）

- vLLM 0.24.0 的 `vllm/config/lora.py:26` 定义为 `MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]`。`LoRAConfig.max_lora_rank` 和 `EngineArgs.max_lora_rank` 都用这个类型，argparse 的 `--max-lora-rank` choices 也由它生成。
- verl 侧有两处检查：`verl/utils/config.py` 的 `validate_config` 在 driver 启动时调用 `get_vllm_max_lora_rank(640)`，rank 超过 512 就抛 `ValueError`；`vllm_async_server.py` 也调用同一个函数。所以训练在 driver 阶段就会退出，到不了 vLLM。
- **哪些地方实际不受 512 限制**（逐处读过 v0.24.0 源码）：
  - LoRA 缓冲区（`lora/layers/base_linear.py`、`column_parallel_linear.py`）按 `lora_config.max_lora_rank` 分配，没有上限。
  - punica GPU 的 shrink kernel 把 rank 当输出维 N，用 `tl.cdiv(N, BLOCK_N)` 加 mask 处理，任意 rank 都可以。expand kernel 把 rank 当 K，`EVEN_K = K % BLOCK_K == 0`，默认 BLOCK_K=32，640 % 32 = 0，走整块路径。
  - `get_lora_op_configs` 没有调优表时用默认配置（未设置 `VLLM_TUNED_CONFIG_FOLDER`）；有调优表时取最近的 key。
  - 加载时只有 `PEFTHelper.validate_legal` 比较 `r > lora_config.max_lora_rank`。
  - CUDA graph 预热用的 dummy LoRA rank 是 `min(max_lora_rank, 8)`。
  - 320 本身就不是 2 的幂，已经在官方列表里，说明 kernel 不依赖 2 的幂。640 = 5×128，块划分方式与 320 同类。
- 结论：要放开 640，**不需要改 vLLM 源码或 kernel**，只要绕过那个 `Literal`。

### 障碍 2：merge=true 时 fp32 合并消除不了舍入（属实，而且更彻底）

- `FSDPEngine._merged_lora_per_tensor_param`（`verl/workers/engine/fsdp/transformer_impl.py:1082` 起）在 `merged_lora_context` 里取 state_dict。FSDP 主权重是 fp32，所以 W+ΔW 本来就是 fp32 算术；但下发前对每个张量**显式 `.to(torch.bfloat16)`**，vLLM 的 `dtype=bfloat16` 也按 bf16 存储。舍入发生在“bf16(W+ΔW)”这一步，与合并时用什么精度无关。
- PR #57 在 2b 学生模型上用 CPU 实算过：bf16 合并会丢掉 55–71% 的 ΔW 元素；in_proj_qkv 的相对误差 0.68，ΔW 均方根 2.4e-5，低于权重 bf16 的半个 ulp。研究线 D1-c 试过随机舍入和 fp16 合并，都没有消除这项差异，和这里的机制一致。
- **舍入损失和 rank 有关**：alpha=2r，缩放固定为 2.0。r640 的 ΔW 幅度一般更大，被舍掉的比例更小，所以 r640_merge 的 rollout 更接近它实际训练出的策略。这本身就可能造成“r640_merge 领先 r320_merge”，正是需要清除的混杂。
- vLLM 不能改用 fp32 服务（见方案 b）。

另外核实了 #57 在生产配置下确实生效：配方里 `engine_kwargs.vllm.lora_target_modules` 写的是 `in_proj_qkv`，不是打包后的名字 `in_proj_qkvz`。vLLM 0.24 的 `is_in_target_modules` 支持“打包父模块（in_proj_qkvz）被子模块名（in_proj_qkv）命中”（`vllm/lora/utils.py:303`），所以生产配置下 #57 能包装到 `in_proj_qkvz`。

## 3. 方案比较

| | a）放开 max_lora_rank，两组都用 merge=false + #57（**推荐**） | b）两组都用 merge=true，让 rollout 权重更精确 | c1）改比 r256 与 r512，都用 merge=false + #57 | c2）r640 训练，同步时用 SVD 截到 rank 512 再服务 |
| --- | --- | --- | --- | --- |
| 混杂 1（丢 in_proj_qkv LoRA） | 消除（#57） | merge 路径本来就没有这个问题 | 消除 | 消除 |
| 混杂 2（bf16 合并舍入） | **消除**：base 保持原 bf16 W0，ΔW 走 adapter 计算（x·A·B），没有 W+ΔW 的舍入 | **消除不了**：vLLM 只能 bf16/fp16 服务；fp32 合并、随机舍入、fp16 合并都已证明不够 | 消除 | 引入新的截断误差，误差和 rank 有关，仍是混杂 |
| 回答的问题 | 正好是 r640 对 r320 | 同上一轮，混杂还在 | “rank 翻倍是否有益”，但不是 640 这个点 | 不干净 |
| 代码改动 | verl 约 +50 行（3 个文件，开关默认关）+ 测试；不改 vLLM | 让 vLLM 用 fp32 服务不可行：LoRA triton op 断言 bf16/fp16，FlashAttention 只支持 fp16/bf16，#57 作者确认 GDN chunk kernel 只收 bf16/fp16；强行用 fp32 权重会让显存翻倍（约 +18 GB），GEMM 吞吐降到 1/2–1/4，而且 rollout 比训练（bf16 计算）更精确，变成新的混杂 | 0（r512 原生支持） | 中等，新写 SVD 同步 |
| 步时 | adapter 路径比 merge 慢：上一轮 r320 merge=false 45.1 s，r320_merge 42.2 s。估计 r320 约 45–46 s，r640 约 50–51 s（按 r320→r512 的 adapter 开销 2.9→5.0 s 线性外推，#57 多出 18 个 GDN wrapper 再加 ≤1 s） | 不适用 | 约 44 / 48 s | 每次同步多一次 SVD |
| 显存 | actor 与上一轮相当（r640_merge 历史峰值 48.6 GiB；merge=false 不需要合并备份，不会更高）。vLLM 的 LoRA 缓冲区随 rank 线性增长，r640 比 r512 多约 25%（约 +0.6–1.2 GB，具体数在冒烟时读）。gpu_memory_utilization 固定 0.9，所以这部分只挤 KV cache；r512 merge=false 上一轮在 0.9 下正常 | — | 与上一轮 r512 相同 | — |
| 风险 | 640 不在 vLLM 官方测试矩阵里（需要 GPU 验证 punica 数值）；#57 本身尚未在 PROD 9B 模型上做 GPU 验证；编译缓存需要隔离 | — | 回答的问题有偏 | 高 |

**选 a 的理由**：只有 a 同时消除了两项混杂，又直接回答 640 对 320 的问题。改动小，默认关闭，开关只影响 rank > 512 的情况（r320 上是空操作）。

**c1 可以作为备选或补充**：如果主人不想在 vLLM 官方矩阵外跑 640，就用 r256 对 r512 检验“rank 翻倍”。如果 GPU 充足，也可以把 c1 加成第三、四组。

## 4. 方案 a 的实现（已在分支上，`47a815cbd`）

- `verl/workers/rollout/vllm_rollout/utils.py`
  - `get_vllm_max_lora_rank(rank, allow_above_vllm_limit=False)`：开关打开且 rank > 512 时原样返回，否则维持原行为（报错信息里提示开关名）。
  - `vllm_cli_max_lora_rank()`：传给 vLLM argparse 的值取 min(rank, 512)。
  - `widen_vllm_lora_config_rank()`：在 `create_engine_config` 之后，把 `vllm_config.lora_config.max_lora_rank` 设为真实 rank。`LoRAConfig` 不校验赋值，engine-core 进程通过 pickle 拿到配置，不会重新校验。
- `vllm_async_server.py`：只在 `run_server` 路径（每个 replica 在单节点内；本配方 TP=1）放宽；`run_headless`（跨节点 replica）遇到这种 rank 直接报 `NotImplementedError`。
- `verl/utils/config.py`：driver 校验读同一个开关 `actor_rollout_ref.model.lora.vllm_allow_rank_above_limit`。
- vLLM 的编译缓存哈希在 worker 编译时才计算（`compilation/backends.py:1029`），这时已经是 640，所以 640 和 512 不会共用编译图。

### 已做的验证（CPU，不占 GPU）

| 测试 | 环境 | 结果 |
| --- | --- | --- |
| `plugins/phimm/tests/test_native_recipe.py -k mixed_ft_opt`（含新增 qkvfix 白名单测试） | 本机 | 10 passed |
| `tests/workers/rollout/rollout_vllm/test_vllm_max_lora_rank_on_cpu.py`（rank 选择、放宽后经 pickle 往返仍是 640、rank 640 的 PEFT adapter 能通过 `validate_legal`、768 仍被拒）<br>`plugins/qwen35_audio/tests/test_lora_manager_wiring.py`（#57 原有 4 组，加新增 rank-640 3 组：TP=1、TP=2 普通、TP=2 fully-sharded；生产 plugin `register()`、vLLM 真实 `LRUCacheLoRAModelManager`、verl 劫持后的加载器、132 个模块落到 96 个 wrapper、逐分片精确比对 640 行缓冲区）<br>`test_lora_in_proj_qkvz.py`、`tests/utils/test_vllm_unwrapped_lora_modules.py` | 远程 pod `v2deff-g1-n1-critical-0`（vLLM 0.24.0；`CUDA_VISIBLE_DEVICES=`，`nice -n 19`，只用 CPU；跑完已删除临时目录） | **30 passed**（118 s） |
| 反向验证：远程副本里把 `widen_vllm_lora_config_rank` 改成空操作 | 同上 | rank-640 用例失败，报 `ValueError: LoRA rank 640 is greater than max_lora_rank 512`，说明测试确实覆盖到了放宽；之后已还原 |
| pre-commit | 本机 | ruff、ruff format、mypy、生成 yaml 检查通过；`check-docs-time-info`、`check-license`、`validate-structure` 三项在 base 上就因既有文件失败（与 PR #57 描述一致），因此 commit 用了 `--no-verify` |

## 5. 配方（`e954e04d0`）

位于 `plugins/phimm/src/recipe/phimm/config/v2611_dev/v2_release/`：

- `remax_v2s3a_v4_ab_eur_fisher_mixed_ft_opt_r320_qkvfix.yaml`：继承 r320 control（mixed_ft_opt：opt_speed 叠加层，从 mixed@1200 merged qwen_hf 新起，512 步，每 100 步验证和保存，0 步验证和最后一步验证，2×8 卡，batch 128，n=16，lr 2.4e-6 cosine）。显式设置 `lora.merge: false`、`lora.vllm_allow_rank_above_limit: true`（r320 上是空操作，这样两组只差 rank），以及 `VLLM_CACHE_ROOT: /tmp/vllm-cache-qkvfix`。
- `remax_v2s3a_v4_ab_eur_fisher_mixed_ft_opt_r640_qkvfix.yaml`：继承上一份，只改 `lora_rank: 640`（alpha 由 2r 推出，为 1280）。

`VLLM_CACHE_ROOT` 的作用：#57 作者实测过，vLLM 的 AOT 编译缓存键不区分哪些层被 LoRA 包装，修复前后共用一个缓存会加载错误的图（`KeyError: 'base_layer'`）。新目录可以确保不复用旧缓存。

### 解析后与上一轮对应组的差异（Hydra compose + resolve 后逐键对比）

带运行名的路径键（`trainer.experiment_name`、`default_local_dir`、`default_hdfs_dir`、`validation_data_dir`、`asr.validation_remote_dir`、`rollout.trace.experiment_name`）只是名字跟着变，下表不再列出。

| 对比 | 有实质差异的键 |
| --- | --- |
| 新 r320_qkvfix 对上一轮 r320（merge=false control） | `lora.vllm_allow_rank_above_limit`: 缺省 → true（r320 上空操作）；`env.VLLM_CACHE_ROOT`: 缺省 → `/tmp/vllm-cache-qkvfix`；**代码**：加入 #57 |
| 新 r320_qkvfix 对上一轮 r320_merge | `lora.merge`: true → **false**；同上两项；代码加入 #57 |
| 新 r640_qkvfix 对上一轮 r640_merge | `lora.merge`: true → **false**；同上两项；代码加入 #57 和放宽补丁 |
| **新 r640_qkvfix 对新 r320_qkvfix（本次的主对比）** | 只有 `lora_rank` 320 → 640、`lora_alpha` 640 → 1280 |

所有训练超参、数据、种子（`data_loader_seed=42`、`rollout.seed=0`）、拓扑、验证集都与上一轮相同。配方测试 `test_mixed_ft_opt_qkvfix_arms_differ_from_the_control_only_in_rank_and_serving` 用白名单锁定了这一点。

附带两个“免费”对比，都是单次运行，只作参考：新 r320_qkvfix 对上一轮 r320，可以看 #57 修复本身的影响；新 r640_qkvfix 对上一轮 r640_merge，可以看 serving 路径（舍入）的影响。

### 五项检查

| # | 检查 | 状态 |
| --- | --- | --- |
| 1 | **配置白名单**：两组只差 rank/alpha；与上一轮只差 merge、开关、缓存目录和代码 | ✅ 解析对比和单测都通过 |
| 2 | **初始化**：`model.path` 是 mixed@1200 `global_step_1200/qwen_hf/`，`resume_from_path=null`，新 experiment 名 | ✅ 配置层面确认；起跑前还要确认本地和 Azure 的 `*_qkvfix` 目录不存在（`resume_mode=auto` 会自动续跑已有目录） |
| 3 | **调度与资源**：512 步，`test_freq=save_freq=100`，`val_before_train`/`val_at_end`=true，2×8 卡，batch 128，n=16，`gpu_memory_utilization` 0.9 | ✅ |
| 4 | **serving 生效**：merge=false；vLLM 实际 `max_lora_rank=640`；#57 包装 132 个模块到 96 个 wrapper（GDN 层的 in_proj_qkvz 已挂 LoRA）；fail-closed 不报错；编译缓存是新的 | ⚠️ CPU 已验证，**需要 GPU 冒烟确认**（见第 6 节）。注意：第 0 步 LoRA 的 B=0，第 0 步验证**发现不了** LoRA 服务错误 |
| 5 | **统计判定力**：单 seed 能否判定约 0.5% 的效应 | ❌ 按 3% 的噪声底**判定不了**，见下 |

### 检查 5：seed 噪声底与判定

记 σ 为“换训练 seed 后，单次运行 OpenLong macro 相对 WER”的标准差，δ 为期望效应 0.5%，双侧 α=0.05、power 0.8：

| σ 的假设 | 每组需要的 seed 数 | 每组 2 个 seed 时可检出的最小效应 |
| --- | ---: | ---: |
| 3%（主人给的噪声底） | 约 565 | 约 8.4% |
| 1% | 约 63 | 约 2.8% |
| 0.3% | 约 6 | 约 0.84% |
| 0.2% | 约 3 | 约 0.56% |

- 按 3% 算，1 个和 2 个 seed 都**无法**判定 0.5%；为此加第二个 seed 不划算。
- 上一轮 5 个 LoRA 组第 512 步 OpenLong macro 的组间标准差只有约 0.29%（均值 8.481，已经包含处理效应）。这些组**共用种子和数据顺序**（common random numbers），所以组间差异会低估独立换 seed 的方差。这说明 3% 可能来自别的口径（例如不同 seed 独立训练、单个子集，或更短的评测集）。**请主人确认 3% 的出处**，它决定是否值得加 seed。
- 建议的判定方式（不加 seed，花费最小）：
  1. 保持**配对设计**：两组用同一数据顺序和同一 rollout seed，这样去掉了一大部分 seed 噪声。
  2. **预先登记主指标**：OpenLong macro 在第 300/400/500/512 步的相对收益 `1 − B/A`（A = r320_qkvfix，B = r640_qkvfix），取四点均值；同时报告每一步的值。
  3. **独立终评加配对 bootstrap**：对两组第 512 步的 checkpoint 在同一评测集上用贪心解码终评（验证本来就是 `do_sample=false`），按录音（440 条）做配对重抽样，算收益的 95% CI。这个 CI 只覆盖测试集抽样噪声，不覆盖训练 seed 噪声，报告里要写明。
  4. 判定规则：第 300–512 步四点都为正，且 bootstrap 95% CI 下界 > 0，记为“方向确认（单 seed）”；任何一点 ≤ 0 或 CI 跨 0，记为“未确认”。只有点估计 ≥ 0.3% 但 CI 跨 0 时，再考虑补第二对 seed（例如 `rollout.seed=1`，数据顺序是否改由主人定）。
- 便宜的前置检查（只用 CPU，不需要重训）：用上一轮已落盘的 `val_data_gen`，先对 r640_merge 和 r320_merge 第 512 步做同样的配对 bootstrap，看 +0.53% 是否超出测试集抽样噪声。如果连测试集噪声都超不出，重跑的期望价值要重新评估。

## 6. 需要的 GPU 验证（由主人定）

| 编号 | 内容 | 资源与时长估计 | 必要性 |
| --- | --- | --- | --- |
| G1 | **PROD 模型 log-prob 等价**：用上一轮 r640_merge 和 r320_merge 第 512 步的 actor checkpoint（已在 Azure），在本分支代码上对比 vLLM adapter 路径（rank 640/320，#57 + 补丁）和 HF fp32 精确 W+ΔW 的逐 token log-prob（做法同 PR #57 的表）。期望 \|Δlogprob\| 均值与 bf16 噪声基线相当（PR #57 在 2b 模型上约为 0.002–0.006），并且明显好于 bf16 merged。这一步同时验证 punica 在 rank 640 下的数值，以及 #57 在 PROD 9B 模型上的效果 | 1×H100，约 1–1.5 h | **强烈建议**。PR #57 的 GPU 表只覆盖 2b 学生模型；PR 描述里还留着一行“GPU 数值验证…等待 GPU 分配”，与表格矛盾，请主人确认 #57 的 GPU 验证状态 |
| G2 | **r640_qkvfix 冒烟**：2×8 卡（或 1×8 卡），`total_training_steps=2`，关掉 `val_before_train`。检查 vLLM 日志 LoRAConfig 的 `max_lora_rank=640`，compile mode 3 + CUDA graph 捕获正常，加载 adapter 时 fail-closed 不报错，记录第 2 步的显存和步时 | 约 30–45 min | 必要；也可以直接起正式训练，只盯前两步，失败立刻停 |
| G3 | **在线监控**（正式训练里，不额外占卡）：`training/rollout_probs_diff_mean` 和 `rollout_actor_probs_pearson_corr`，两组应当相当，并且优于上一轮 merge 组在同一步的值 | 0 | 建议 |

正式训练资源估计：每组 2×8 卡。r320_qkvfix 约 45–46 s/步；r640_qkvfix 约 50–51 s/步。按上一轮的口径（从 Pool 创建到 Pod 归零乘 16 卡的保守上界），r320 约 146–150 GPU·h，r640 约 155–165 GPU·h，**两组合计约 300–315 GPU·h**，并行跑墙钟约 9–10 h。起跑前先用 `bls` 确认空闲，不占正在训练的 GPU。

## 7. 需要主人决定

1. **是否采用方案 a**（verl 侧放开 rank 640，默认关闭，不改 vLLM）。如果不想在 vLLM 官方矩阵外跑 640，可以改用 c1（r256 对 r512），或者把 c1 加成第三、四组。
2. **3% 噪声底的出处和口径**，以及判定规则：是否接受第 5 节的“单 seed、配对设计、预登记四点均值、独立终评加配对 bootstrap CI”。还是要求 2 个 seed？按 3% 算，2 个 seed 也判定不了 0.5%。
3. **GPU 验证做哪几项**：G1（1×H100，约 1–1.5 h，建议先做）；G2 单独冒烟，还是直接起正式训练只盯前两步。
4. 是否先做**零 GPU 成本的前置检查**：用上一轮已有的 val 输出，对 r640_merge 和 r320_merge 做配对 bootstrap。
5. #57 目前是 OPEN，复审已过。训练用的是本分支 commit `e954e04d0`（包含 #57 和补丁）。是否等 #57 合入后再在合入后的 commit 上跑？

## 附：复现命令

```bash
# 解析配置并对比（本机，只需要 hydra/omegaconf）
PYTHONPATH=plugins/phimm/src:. python -m pytest -q plugins/phimm/tests/test_native_recipe.py -k mixed_ft_opt
# vLLM 0.24.0 节点，只用 CPU
CUDA_VISIBLE_DEVICES= PYTHONPATH=plugins/qwen35_audio/src:. nice -n 19 python -m pytest -q \
  tests/workers/rollout/rollout_vllm/test_vllm_max_lora_rank_on_cpu.py \
  plugins/qwen35_audio/tests/test_lora_manager_wiring.py \
  plugins/qwen35_audio/tests/test_lora_in_proj_qkvz.py \
  tests/utils/test_vllm_unwrapped_lora_modules.py
```

所有错误率收益都是相对值 `1 − B/A`。本报告由 AI（Claude）辅助撰写，未起训练，也未开 PR。
