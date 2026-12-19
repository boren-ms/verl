# CNN v1a.1 单数据源 RL：CPU 准备与启动门槛

Last updated: 2026-12-18 17:22 PST

## 当前状态

仅完成 CPU 准备，没有提交训练、使用 GPU、创建或恢复 pool。正式 v1a.1 的发布通知、固定路径和 SHA256 尚未收到，不能使用旧 v1a 开训。分支为 `boren/cnn-v1a1-openlong-rl-prep`，base 为 fetch 当时最新的 `origin/boren/main_2611_dev`：`d7562143840bb6a095a4aa114326139e558b777e`，commit 时间为 2026-12-18 14:12:02 PST。

主人最新更正优先：不做 random split，直接使用 manifest 的多元素 `audio_path` 和约 30 s 现成分段；不修改 loader、切分、scorer 或奖励分配。Researcher 已确认 `context_aware.enable=true`，保持 v2d_eurs 的 generated text history、`max_history=2`，不是先前误传的 false。`segment_reference_texts` 仅作 QA，不用于 reference-context prompt 或逐段奖励。

## 配置与完整 diff

新配方为 `plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_cnn_v1a1_chunk60_90.yaml`，直接继承 `v2611_dev/opt_base.yaml`。它显式恢复 v2d_eurs 的 GSPO、seed checkpoint、reward identity normalization 和 generated context 设置，避免同时继承两条 base 链导致 Hydra 的 `model_engine` 重复声明。

与当前 dev 的 v2d_eurs 完整 Hydra 解析结果相比，实质变更如下；完整逐字段机器 diff 保存在 `/tmp/cnn-v1a1-rl-prep-20261218/hydra-diff-qa-only.json`。该证据明确标为 QA：使用旧 v1a 审计行数说明预算公式，manifest 实际是三条 QA 快照，绝不是可提交的训练配置。

| 字段 | v2d_eurs | 新配方 |
| --- | --- | --- |
| `data.train_data` / `data.mix` | 多来源，175,056 行/遍 | 只用正式 v1a.1 chunk60_90，包括 >90 s 句的附加窗口；全量各一次 |
| `data.val_data` | OpenLong、AISHELL、URGENT、ES_MLS | 只保留原 OpenLong 三集 |
| `trainer.total_epochs` | 2 | 1 |
| `trainer.total_training_steps` | 2734 | `floor(正式 manifest 行数 / 128)` |
| `asr.expected_training_rows` / `expected_training_steps` | 175056 / 2734 | 正式发布后实数 / 同上步数 |
| `trainer.resume_mode` | auto | disable，从原 seed 重新训练，不捡历史 RL 状态 |
| `actor_rollout_ref.model.lora.merge` | false | true |
| actor 参数与 optimizer offload、ref 参数 offload | true | false |
| vLLM `compilation_config.mode` | 0 | 3 |
| vLLM `max_num_seqs` | 32 | 128 |
| `data.val_batch_size` | 256 | 512 |
| runtime 三个 P3-A env 开关 | 未设置 | 字符串 `1` |
| reward 路由 | 原训练来源 | `cnn_chunk60_90_v1a1: train_librispeech`，删除已停用的训练来源路由 |
| 实验名及派生输出目录、trace 实验名 | 原名称 | CNN 专用名称 |

三个 env 开关是 `VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES`、`VERL_FUSE_OLD_LOG_PROB_REF`、`ASR_PREPROCESS_CACHE`。`max_num_batched_tokens` 两边均为 155648；新配方继续使用 `32 * max_model_length`，不随并发数放大。已停用的 `_eur_*`、`_split_*`、`_quartr_*` 等辅助配置组也不再组合，不是混入这些数据。

其余设置经回归比较与 v2d_eurs_fast 相同：2 节点 × 8 GPU，每步 parent batch 128，rollout `n=8`，lr `2.4e-6`，LoRA r320/alpha640，模型长度4864，GSPO clip low/high `0.0003/0.0004`，seq-mean-token-mean，原 seed checkpoint、reward 配置及 generated context 均不变。`test_freq=200`、`save_freq=100` 与 v2d_eurs 对齐；不继承 fast 的 `test_freq=400`。

正式路径通过 `CNN_V1A1_MANIFEST` 提供，正式行数通过 `CNN_V1A1_TRAIN_ROWS` 提供，二者无默认值，缺失时完整 Hydra 解析失败。路径、SHA256 和行数必须先在发布核验中绑定；这两个环境变量不是发布验证或启动授权的替代品。提交 wrapper 不应重新注入 `DATA_PATH`、`USER_HOME_PATH`、`USER_DATA_PATH`、`USER_OUTPUT_PATH`。

混合预算使用 `epoch: 1`，保留实际来源的全部行各一次，再由现有 trainer 将实际长度与 `expected_training_rows` 独立比较。不能用声明行数作为 `sample` 预算，否则错误来源会被重复或截断到声明长度，掩盖发布错配；独立 Codex 审查发现的该 P2 已修复。回归使用真实 `ASRDataset` 的三条内存来源和 `ASRTrainerMixin` 原生护栏，确认始终保留三个唯一 parent，声明两行或四行均报错，声明三行通过。

## 真实旧 v1a 数据的 CPU 兼容性实测

输入来自已发布的 `longform_v1a/chunk60_90/en.jsonl`，只用于 QA。为保护本机磁盘余量，未保留约 1.1 GiB 的未完成全量下载，也没有声称已独立验证整个旧 manifest 的 SHA256；保留三条完整 JSONL 原行。发布的旧 `audit.json` 记录 101,741 行与 SHA256 `faad929ec575fad90048996a1c8910ac5bfd0174d71a1be69e1402931b28e190`，不代表 v1a.1。

真实执行 `ASRDataset`、`expand_segments`、`load_raw_audio` 和现有 `score_response`：

| QA sample | 分段 | 实测时长 s | 结果 |
| --- | --- | --- | --- |
| `ENGLISH/02448999/window000000` | 2 | 32.985、27.893 | 多元素列表与 `;` 拼接保持顺序 |
| `ENGLISH/02448999/window000012` | 3 | 38.353、20.114、22.717 | 三段及各段参考一一对应 |
| `ENGLISH/02525825/window000030` | 2 | 36.268、8.862 | `#start:end` 裁剪真实读取成功，保留原短尾 |

七段均为 16 kHz，帧数与原始 `audio_length` 在两帧容差内相符。三个 parent 的 `text` 均等于按序拼接的 `segment_reference_texts`；各展开段保留完整 parent `reward_model.ground_truth`。用各段参考构造人工 oracle response，真实 scorer 得到 word accuracy=1、相对同一 greedy 的 `d_word=0`、共享 sample R=0.05，且与 v2d_eurs 相同 scorer 的输出逐字段相等。这只是格式、参考路由和奖励一致性验证，不是 seed 识别质量或实际 RL 收益。

共享 R 的分配由已有 `test_training_scores_combined_responses_once_and_shares_reward`（context 开/关均覆盖）及 parent-reference 回归验证；未进行 GPU rollout。实际代码是 `ASRAgentLoop.run` 对所有原始新生成分段 response 一次评分，然后把同一个 `result["score"]` 写到每段输出。generated context 使用模型历史，不用参考文本。

本机 `bbb cp` 默认并发曾超时，使用 `--concurrency 1 --retry-count 1` 预取三个小 audio pack 后，原 loader 从标准本地缓存读取成功；未修改远程路径、音频、时间选择器或 loader。第一个 pack 的 SHA256 为 `f354ae4cfa11a0f7495407252e36f6b10e0854a4d1d999946ba4e0014e3f77a5`。详细逐段帧数与 waveform hash 在 `/tmp/cnn-v1a1-rl-prep-20261218/loader-reward-receipt.json`。

## 预算、节点与启动前五项检查

正式 v1a.1 行数尚未知，因此正式步数、GPU 时和 ETA 均待发布后计算，不能用旧版预算请求开训。对旧 v1a 的 101,741 行仅作公式示例：原 trainer `drop_last=true`，一遍为794个满 batch，尾部109行不进入 optimizer step；沿用该行为，不擅改 batch 或 dataloader。必须在确认单中明确这不等于每行均用于梯度更新。

若临时借用历史 P3-A 的24.73 s/step，仅旧版794步的训练主体就是约5.45 h、87.27 GPU·h，尚未计入 seed/周期/最终验证、编译、数据读取、保存和终评；CNN 分段分布不同，该数值不是实测 ETA 或上限。正式发布后要重新报告预算与预计结束的绝对 PST 时间。

2026-12-18 PST 本次准备期间已只读运行 `bls` 并查看 pool suspend 状态。未选择或恢复任何他人 pool，也未触碰 EUR 资源；没有可据此占用的已授权 CNN 2节点 pool。拟使用独立 CNN 2节点 pool，但具体名称、空闲节点、配额和权属须在正式启动确认单中核实，不能挪用看似 suspended 的其他研究线资源。

| 检查 | 当前结论 |
| --- | --- |
| 收益上限相对 seed 噪声 | 未满足：缺同口径 OpenLong seed 误差明细及可用噪声估计，不把其他 run 的差值当成本实验噪声 |
| 扣除参考冲突位置后的净收益 | 未满足：缺候选输出及参考冲突掩码，不能把 oracle QA 当净收益 |
| 一次只改一个因素 | 条件满足：研究因素是 CNN 单数据源一遍训练；P3-A 是主人明确要求的执行基底，不把与旧普通配置的差异冒充单因素消融；context、奖励、seed、batch 不变 |
| 门槛不低于可检测最小效应 | 未满足：缺效应门槛和配对 bootstrap 的 MDE 估计，待同口径 seed 明细核定 |
| 评测链路差异小于待测效应 | 未满足：计划 seed 与候选走同一当前 dev 链路，但未取得同口径 seed 输出或完成链路桥接核验 |

以上缺口必须原样回报，不能用默认百分比补齐。正式发布后通过 `ask` 提交步数/GPU时/ETA、节点与pool、正式 Hydra diff 和这五项结论，取得明确确认前不提交训练。

四项未满足门槛的缺口目前均无法定量：没有同链 seed 明细就无法给出噪声与收益上限差值；没有参考冲突掩码及候选输出就无法计算冲突剔除后的净收益；没有预设效应门槛及 paired bootstrap 就无法比较门槛与 MDE；没有 bridge 或同链 seed 输出就无法约束评测链差异。建议分别先取得同链 seed 明细并估计噪声与可改善错误预算、冻结冲突掩码后报告全量及剔除口径、用配对数据估计 MDE 并预注册门槛、用固定样本对齐评测链；候选尚未生成的检查只能在训练后完成，是否允许带这些缺口探索性开训须由 Researcher 明确确认，不视为自动通过。

## 启动后监控与终评约定

- 前台阻塞监控，NaN/Inf 独立硬停保持不变。2026-12-18 PST 协调者要求参照 OPD 2b 写成以下建议，待 Researcher 确认，不作为已获授权的执行规则。
- `entropy < 0.2` 只报告，不单独停训。建议组合停训条件为三项同时成立：输出长度相对同口径 seed 缩短10%以上、重复率大于5%、OpenLong macro WER 连续两轮比 seed 差10%以上（`B/A > 1.10`）；三集及宏均值每轮仍均报告。
- 以上将“组合条件”按 AND 理解；输出长度的聚合单位、重复率定义与分母、两项生成指标是否也须连续两轮满足仍待 Researcher 确认，不自行补阈值。正式执行以确认回复为准，不能把 entropy 低于阈值或单集 WER 恶化自动当作组合停训触发。
- 每轮使用同一 seed checkpoint 的 E21、E22、CORAAL 为 A，候选为 B，格式为“WER A → B（收益 x%）”，`x=100*(1-B/A)`。v2d_eurs checkpoint 只作参考，不作收益分母。
- E21/E22 按语料累计错误数/参考词数；CORAAL 使用八个子集 WER 的宏均值，OpenLong 为 E21/E22/CORAAL 三集等权宏均值，不能拿 pooled CORAAL 替换。
- 终评保留同录音配对、同样本覆盖的 seed/候选明细，报告95%配对 bootstrap CI 和 D/I/S；每次重采样后按上述层级重新聚合，不平均 utterance WER，不从聚合 WER 猜 D/I/S。重采样单位和潜在节目/说话人相关性作为统计局限说明。
- resume 获授权后仍须按惯例 editable install 与 import 检查。brix 不可用时仅对获授权本任务 pool 使用指定 `kubectl --context prod-westus2-cw-6 -n boren patch pools.brix.openai.com ...`，并用 `bls` 核实。

## 测试与评审状态

行数护栏修复后361项 CPU 测试通过，最终复测耗时70.93 s，日志为 `/tmp/cnn-v1a1-rl-prep-20261218/cpu-tests-row-guard-final.log`；新增测试已整理入现有 `test_native_recipe.py`，该文件本来就在 ASR speedup CPU workflow 内，不另改 CI。新增配方测试还覆盖 env 必填、单数据源、OpenLong 集合、预算公式、实际来源行数错配拒绝，以及除授权的数据/预算/实验元数据差异外与 fast 配方完全相同的配置。

```bash
PYTHONPATH=plugins/phimm/src:plugins/qwen35_audio/src:. \
  VERL_USE_EXTERNAL_MODULES="" VERL_USE_EXTERNAL_PLUGINS=none OMP_NUM_THREADS=1 \
  uv run --no-project --python /tmp/v2d-eurs-speedup-venv/bin/python python -m pytest -q \
  plugins/phimm/tests/test_native_recipe.py plugins/phimm/tests/test_agent_loop.py \
  plugins/phimm/tests/test_context_prompt.py plugins/phimm/tests/test_audio_rounded_eof.py
```

Ruff check/format 和 `git diff --check` 通过。pre-commit 已执行，文档时间检查、license 和 test structure 三项被既有文件阻碍：旧文档缺更新时间、既有 `test_audio_ffmpeg.py` 缺 license、既有 `tests/skills` 和 `tests/recipe` 不在结构 allow-list；其余 hook 通过，不扩大修改这些无关文件。日志为 `/tmp/cnn-v1a1-rl-prep-20261218/pre-commit.log`。

当前尚未提交或创建 PR，独立 Codex review 和针对行数护栏的复审已完成。复审于2026-12-18 17:18 PST 关闭唯一 P2，最窄 CPU 回归为6 passed、74 deselected、10.70 s，修复范围内未发现新增问题或代码阻塞；这不替代正式数据核验或人类签核。已检查本 fork 及上游 open PR；本 fork #38 负责 CNN 数据生产与评测配置，本变更只负责独立 RL 配方，不重复其数据生成实现。未提供关联 GitHub issue，因此不能假造 issue 编号完成 issue 检查。遵守 AGENTS 的人类责任要求：人类提交者仍须理解、逐行复核并运行相关测试；不能把纯 agent 产物冒充已满足该要求的 PR。全文和实现使用 AI assistance。
