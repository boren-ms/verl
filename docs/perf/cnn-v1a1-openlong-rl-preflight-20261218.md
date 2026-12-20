# CNN v1a.1 单数据源 RL：CPU 准备与启动门槛

Last updated: 2026-12-19 09:59 PST

## 当前状态

已先创建 Draft PR #43、独立核验正式 v1a.1 全量 manifest，再于2026-12-18 18:01:44 PST提交唯一训练 run `cnn-v1a1-openlong-p3a-n1-20261218-1802`。18:35 PST Ray RUNNING，已观察到 optimizer step5，实际 W&B 链接及完整 step0 基线见后文。主人已明确批准带科学缺口的探索性训练，并授权仅将原规模改为 1 节点 × 8 GPU，其余 parent batch、n、lr 等不变。分支为 `boren/cnn-v1a1-openlong-rl-prep`，base 为 fetch 当时最新的 `origin/boren/main_2611_dev`：`d7562143840bb6a095a4aa114326139e558b777e`，commit 时间为 2026-12-18 14:12:02 PST；启动代码为 `0379710494694375e09ca744134e4c4b12e1135e`。

正式固定路径为 `az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/longform_v1a/_versions/v1a.1/chunk60_90/en.jsonl`，发布 SHA256 为 `bb4720b6307126c4e7a54927e7212ae37f13636c1d5eb0a0f383878abf741f02`，声明 105,421 parent、210,863 段、1,847.10 h，包含 gt90 附加窗口 3,675 条、31.14 h。不使用可变 canonical 路径训练，不过滤发布保留的短窗。

独立流式核验于17:54 PST通过：1,173,866,829 bytes，SHA256完整匹配，105,421唯一parent、210,863段、1847.0956655208324 h；全部parent text等于按序拼接段参考，audio_path/segment_reference_texts/audio_length全量等长。receipt为 `/tmp/cnn-v1a1-rl-prep-20261218/v1a1-release-receipt.json`。正式版另以同三条七段重复真实CPU loader/scorer/audio QA通过，证据为同目录 `v1a1-loader-reward-receipt.json`，不把旧版receipt冒充正式版核验。

主人最新更正优先：不做 random split，直接使用 manifest 的多元素 `audio_path` 和约 30 s 现成分段；不修改 loader、切分、scorer 或奖励分配。Researcher 已确认 `context_aware.enable=true`，保持 v2d_eurs 的 generated text history、`max_history=2`，不是先前误传的 false。`segment_reference_texts` 仅作 QA，不用于 reference-context prompt 或逐段奖励。

## 配置与完整 diff

新配方为 `plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_cnn_v1a1_chunk60_90.yaml`，直接继承 `v2611_dev/opt_base.yaml`。它显式恢复 v2d_eurs 的 GSPO、seed checkpoint、reward identity normalization 和 generated context 设置，避免同时继承两条 base 链导致 Hydra 的 `model_engine` 重复声明。

与当前 dev 的 v2d_eurs 完整 Hydra 解析结果相比，实质变更如下；固定正式路径和发布行数组合出的逐字段 diff 保存在 `/tmp/cnn-v1a1-rl-prep-20261218/hydra-diff-v1a1.json`，完整配置为同目录 `v1a1-effective.yaml`。数据真实性另由独立全量 release receipt 证明，Hydra compose 本身不证明 SHA256。

| 字段 | v2d_eurs | 新配方 |
| --- | --- | --- |
| `data.train_data` / `data.mix` | 多来源，175,056 行/遍 | 只用正式 v1a.1 chunk60_90，包括 >90 s 句的附加窗口；全量各一次 |
| `data.val_data` | OpenLong、AISHELL、URGENT、ES_MLS | 只保留原 OpenLong 三集 |
| `trainer.total_epochs` | 2 | 1 |
| `trainer.total_training_steps` | 2734 | `floor(105421 / 128) = 823` |
| `asr.expected_training_rows` / `expected_training_steps` | 175056 / 2734 | 105421 / 823 |
| `trainer.nnodes` | 2 | 1，主人明确授权，其余 batch/n/lr 不变 |
| `trainer.val_before_train` | false | true，补齐同链 seed step 0 明细与监控基线 |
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

除表中明确授权差异外，其余设置经回归比较与 v2d_eurs_fast 相同：每节点 8 GPU，每步 parent batch 128，rollout `n=8`，lr `2.4e-6`，LoRA r320/alpha640，模型长度4864，GSPO clip low/high `0.0003/0.0004`，seq-mean-token-mean，原 seed checkpoint、reward 配置及 generated context 均不变。`test_freq=200`、`save_freq=100` 与 v2d_eurs 对齐；不继承 fast 的 `test_freq=400`。

配方支持通过 `CNN_V1A1_MANIFEST` 和 `CNN_V1A1_TRAIN_ROWS` 组合，二者无默认值，缺失时完整 Hydra 解析失败。正式提交优先显式覆盖 `data.train_data.0.jsonl_paths` 和 `asr.expected_training_rows=105421`，不依赖 wrapper 传播 CNN env。路径、SHA256 和行数必须先在发布核验中绑定；提交 wrapper 不重新注入 `DATA_PATH`、`USER_HOME_PATH`、`USER_DATA_PATH`、`USER_OUTPUT_PATH`。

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

正式发布 105,421 行，原 trainer `drop_last=true`，一遍为823个满 batch，尾部77行不进入 optimizer step；沿用该行为，不擅改 batch 或 dataloader。这不等于每行均用于梯度更新，epoch:1 保证的是来源混合不重采样。

历史 P3-A 2×8 为24.73 s/step，1×8 暂按墙钟翻倍估计49.46 s/step：823步训练主体约11.31 h、90.46 GPU·h，尚未计入 seed/周期/最终验证、编译、数据读取、保存和终评。CNN 分段分布不同，该代理不是实测 ETA 或上限；例如18:00 PST启动，主体约2026-12-19 05:18 PST结束，绝对 ETA 必须按真实启动时刻及前20–30步实测速度重算。投影超过300 GPU·h就停下报告；1×8显存不足先停问，不自行改 batch 或 offload。

2026-12-18 PST 已先运行 `bls`、查看 pool suspend 状态并核实 exact name 未占用，再申请独立 `cnn-v1a1-rl-n1-critical` 1×8 pool。通过正常scheduler分配至 `dh110-r142-node-01`，8×NVIDIA H100 80GB HBM3；pool UID为 `854bf373-e4d8-43fa-abc9-a00a47bf2b6c`，pod UID为 `7fe858e0-42cb-474e-9deb-a2868623a63c`。17:56:25 PST已分配，main容器17:58:33 PST启动；预算保守从分配计时。不挪用他人、EUR、受保护 pool，特别不动 OPD 2b 的 e3 或 remax-segcf-n0-n1-critical。

配置与实际imageID均为 `iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830`。bpush snapshot与remote HEAD匹配启动commit；editable注册三个当前包，无runtime依赖重装。torch 2.11.0+cu130、CUDA13、Ray 1节点8GPU均核实；W&B只用现有namespace Secret的secretKeyRef，未读出key。独立Ray smoke `cnn-v1a1-readiness-20261218-1800` 为SUCCEEDED，验证Hydra、多语奖励、HF/vLLM注册和8个不同GPU各自backward，不能把它当作完整ASR模型容量或质量证明。实际提交显式固定manifest和105421行，没有重新注入四个保留路径env。

按18:01:44 PST提交，49.46 s/step代理得到训练主体ETA为2026-12-19 05:20 PST，未含其他开销；真正总ETA须前20–30步后重算。输出root为 `az://orngwus2cresco/data/boren/outputs/v2611/cnn-v1a1-openlong-p3a-n1-20261218-1802`。前台阻塞外部watchdog已运行，六项CPU边界测试通过；原始训练/奖励代码未作监控改动。

18:58 PST 首次实测重算取代上述代理：已完成22步，22个训练step中位82.97355 s/step，预算使用保守上中位82.97841 s/step，范围77.51–211.40 s/step。累计8.24 GPU·h，剩余801步加5轮验证，每轮验证allowance1753.81 s（初始化/seed验证开销与已观测testing的较大者）；投影总175.43 GPU·h，距300上限余量124.57 GPU·h，ETA为2026-12-19 15:52 PST。该投影包含现有开销但不是完工承诺；检查点、后续真实验证耗时和数据分布会使它变化，watchdog持续滚动重算，超过300即停报。实测receipt为 `/tmp/cnn-v1a1-rl-prep-20261218/step20-throughput.json`。step12起观测低熵，按已定规则单独不停止，下一轮候选完整验证在step200。

| 检查 | 当前结论 |
| --- | --- |
| 收益上限相对 seed 噪声 | 未满足，探索性：18:33 PST 已补同链 step0 明细，但仍缺重复 seed 噪声估计，不把其他 run 的差值当成本实验噪声 |
| 扣除参考冲突位置后的净收益 | 未满足：缺候选输出及参考冲突掩码，不能把 oracle QA 当净收益 |
| 一次只改一个因素 | 条件满足：研究因素是 CNN 单数据源一遍训练；P3-A 是主人明确要求的执行基底，不把与旧普通配置的差异冒充单因素消融；context、奖励、seed、batch 不变 |
| 门槛不低于可检测最小效应 | 未满足：缺效应门槛和配对 bootstrap 的 MDE 估计，待同口径 seed 明细核定 |
| 评测链路差异小于待测效应 | 未满足，探索性：同链 step0 输出已取得，仍未完成 bridge 核验及差异上限量化 |

四项均标为“未满足，探索性”，不能用默认百分比补齐，也不宣称五项通过。主人已明确批准本次探索性训练；正式 manifest 全量核验通过且运行时检查通过后可启动，不再等待第二次配置确认。step0 补同链 seed 明细，但不自动补齐噪声、冲突 mask、MDE、bridge。

四项未满足门槛的缺口目前均无法定量：没有同链 seed 明细就无法给出噪声与收益上限差值；没有参考冲突掩码及候选输出就无法计算冲突剔除后的净收益；没有预设效应门槛及 paired bootstrap 就无法比较门槛与 MDE；没有 bridge 或同链 seed 输出就无法约束评测链差异。建议分别取得同链 seed 明细并估计噪声与可改善错误预算、冻结冲突掩码后报告全量及剔除口径、用配对数据估计 MDE 并预注册门槛、用固定样本对齐评测链；候选尚未生成的检查只能在训练后完成。

## 启动后监控与终评约定

### 18:35 PST 同链 seed 与监控校验

W&B 实际 run 为 `https://msaip.wandb.io/genai/v2611/runs/y38wk1t0`；运行时验证目录为 `/root/checkpoints/v2611/cnn-v1a1-openlong-p3a-n1-20261218-1802/val_data_gen`，不使用 CPU 配置解析时的 `/home/boren` 路径。step0 原始 `0.jsonl` 已核实精确 `Dumped generations to` 完成日志和440条完整记录，包含 E21 44条、E22 125条、CORAAL 271条；SHA256 为 `8543ff303cf24cc07b9cc835a1fc70af075018d901687e5ea2d96153e89d2460`。

| 同链 step0 | WER A → A | 收益 |
| --- | --- | --- |
| E21 | 8.84485% → 8.84485% | 0% |
| E22 | 9.69355% → 9.69355% | 0% |
| CORAAL 八子集宏 | 13.27824% → 13.27824% | 0% |
| OpenLong 三集宏 | 10.60555% → 10.60555% | 0% |

seed 平均输出8189.17955 tokens，条内5-gram重复率3.67577%。这些是同链参考点，不是 RL 候选收益或跨 seed 方差证据；四项科学门槛仍未满足，探索性。18:35 PST 观察到 step5/823、entropy=0.24425，无 OOM/NaN/Inf，预算累计约5.10 GPU·h，正式速度投影仍等前20–30步。

独立 Codex 复审指出外部临时监控可能在异步 JSONL 未写完时固化 seed，以及把空输出计为1 token的边界问题。两处已仅在 `/tmp/cnn-v1a1-rl-prep-20261218` 修复：必须等精确文件完成日志，旧监控状态重新核算并确认完成；空输出保留0。9项 CPU 回归通过，重新核算后的440行、SHA256与长度均值均与原值一致；仅重启外部监控，没有改动或重启 Ray 训练。终评脚本另修复零参考分母和 seed 零错误率 bootstrap 尾部：保留合法零参考插入，明确报告 CI 不可用及抽样数，不筛掉非有限相对收益，同时给配对绝对错误率差；4项合成回归通过。18:41 PST 独立 Codex 只读复审已关闭全部四项，13项 CPU 回归及离线 monitor AST 四场景、零参考插入和全零 seed 两场景均通过，无新增阻塞；审查未连接真实 Ray，真实完整 artifact 与重启效果由本 worker 另行核实，终评实际候选数据尚未生成。

- 前台阻塞监控，NaN/Inf 独立硬停。以下按协调者最新明确授权的 OPD 2b 口径执行，替代先前 AND 三项的建议。
- `entropy < 0.2` 单独出现只报告；低熵同时满足下列任一项就停：同一验证集平均输出 token 数比 step0 seed 短10%以上；验证输出5-gram重复率大于5%；OpenLong macro WER比seed差10%以上（`B/A > 1.10`）。
- 独立兜底：OpenLong macro WER连续两次验证比seed差10%以上，不论entropy都停。5-gram按单条输出内重复窗口数/全部窗口数累计，tokenization与验证 response_ids 同链；不把跨样本重复计入。每轮均报告三集及宏均值。
- 每轮使用同一 seed checkpoint 的 E21、E22、CORAAL 为 A，候选为 B，格式为“WER A → B（收益 x%）”，`x=100*(1-B/A)`。v2d_eurs checkpoint 只作参考，不作收益分母。
- E21/E22 按语料累计错误数/参考词数；CORAAL 使用八个子集 WER 的宏均值，OpenLong 为 E21/E22/CORAAL 三集等权宏均值，不能拿 pooled CORAAL 替换。
- 终评保留同录音配对、同样本覆盖的 seed/候选明细，报告95%配对 bootstrap CI 和 D/I/S；每次重采样后按上述层级重新聚合，不平均 utterance WER，不从聚合 WER 猜 D/I/S。重采样单位和潜在节目/说话人相关性作为统计局限说明。
- resume 获授权后仍须按惯例 editable install 与 import 检查。brix 不可用时仅对获授权本任务 pool 使用指定 `kubectl --context prod-westus2-cw-6 -n boren patch pools.brix.openai.com ...`，并用 `bls` 核实。

### 19:41 PST 外部安全护栏复审与分项统计准备

训练仍为同一 run，未改动或重启 Ray 训练；当前已到 step53/823，低熵单独出现，无 OOM/NaN/Inf，投影约175.85 GPU·h，仍低于300上限。外部监控新增 OOM 独立停止后，独立 Codex 审查发现“已识别停止原因，却可能先被 tokenizer/统计异常阻断”的安全缺陷；已改为 OOM/NaN/Inf/预算原因先按精确 submission ID 请求停止，再跳过非必要验证统计，仅重新部署并重启外部 monitor。CPU AST 回归覆盖三类原因且要求仅调用一次精确 job 的停止请求；未在真实作业上故意触发停止。

原生440行 step0 artifact 只有 `n_ref/n_err`，没有保存 D/I/S。终评准备采用独立 CPU 工具 `enrich_dis.py`，从原始 `asr_detail.segment_outputs` 按 `get_hyp_text(version=2609)`、原生 English scorer 和 `kaldialign==0.12.0` 重算，逐行要求 parent 参考及 `n_ref/n_err` 完全一致才输出新的 D/I/S artifact，不修改原始文件或训练奖励。首行复算为参考1550词、错误152，其中 S74/D59/I19；全量补全仍在进行，首行一致不等于440行均已通过。

另一项独立审查发现补全工具的 input/output/partial/receipt 路径别名可能覆盖原始输入；已在任何写入前对四路径全部六对执行 `resolve/samefile` 校验，含软链接和硬链接。两项 P1 均于19:31 PST 独立 Codex 复审关闭，21项 CPU 回归全部通过，额外离线桩覆盖 RUNNING/PENDING 各三类停止原因及12个路径别名场景；未连接真实 Ray、未运行真实停止，也不宣称具备并发路径替换防护。相关临时工具不进入训练代码，不把统计链 QA 当作模型收益。

### 19:53 PST 同链 seed D/I/S 全量校验完成

CPU补全已完成440行，全部 parent 参考及 `n_ref/n_err` 与原生保存值逐行精确一致。原始 artifact SHA256 为 `8543ff303cf24cc07b9cc835a1fc70af075018d901687e5ea2d96153e89d2460`，独立补全文件 SHA256 为 `422c4d922ed3d35ed572a65dd86fc0e438ca6803e2986506f28d38a577fdab53`。同 seed 自配对10,000次统计链 QA 中，四聚合 WER 与原生 `0.metrics.json` 的差均小于1e-12，D/I/S分项和等于WER，配对绝对差及其CI均为0；这只是统计链 QA，不能当候选收益、跨seed方差或 bridge 门槛已满足的证据。

| seed口径 | 替换率 S | 删除率 D | 插入率 I | WER |
| --- | --- | --- | --- | --- |
| E21 | 3.29467% | 4.15582% | 1.39436% | 8.84485% |
| E22 | 4.42349% | 2.48060% | 2.78946% | 9.69355% |
| CORAAL 八子集宏 | 4.62071% | 7.27746% | 1.38007% | 13.27824% |
| OpenLong 三集宏 | 4.11296% | 4.63796% | 1.85463% | 10.60555% |

本地证据为 `/tmp/cnn-v1a1-rl-prep-20261218/seed-step0-dis-receipt.json`、`seed-self-pair-qa.json` 和 `seed-dis-qa-summary.json`；原始输出保持不变，终评实际候选须以相同步骤逐条核验再配对，不能用seed自配对替代候选CI。

### 23:26 PST step200 中期验证

step200完整440行、精确完成marker及同step console均已确认，覆盖及参考 identity SHA256 与seed一致；原始候选 artifact SHA256 为 `d27b0ad7b2c73987c26a5286e6dc7a7317a7423725e4e9b83d9f3e4bf6cc2bd1`，本地下载已核验一致。此为同一 run 的中期端点，不是最终823步结果。

| 口径 | WER seed → step200 | 收益 `1-B/A` |
| --- | --- | --- |
| E21 | 8.84485% → 8.91578% | -0.8019% |
| E22 | 9.69355% → 9.74901% | -0.5721% |
| CORAAL 八子集宏 | 13.27824% → 13.18828% | +0.6775% |
| OpenLong 三集宏 | 10.60555% → 10.61769% | -0.1145% |

macro绝对差约+0.01214个百分点，不以这个未附CI的微小差异宣称显著改善或退化。验证对应entropy为0.13121；平均输出8189.18→7947.40 tokens，缩短2.952%，条内5-gram重复率3.35688%。低熵单独出现，没有超过10%的长度缩短、5%重复率或10% macro WER退化，因此未触发保护组合或连续退化兜底，继续同一训练。23:26 PST附近已观察step203/823，累计43.92、投影172.59 GPU·h，ETA约2026-12-19 15:31 PST；滚动预算仍受300上限约束。

已按要求向协调者回报三集及宏收益，候选 D/I/S 同链逐行复算与10,000次配对CI已在本机CPU完成。配对收益95% CI：E21 [-2.761065%, +1.045055%]，E22 [-2.260867%, +1.005036%]，CORAAL [-0.235053%, +1.545117%]，OpenLong宏 [-0.946113%, +0.683443%]，全部跨0；宏配对绝对WER差95% CI为[-0.0737156, +0.0986377] pp，不宣称明确改善或退化。按语料及CORAAL八subset分层、parent行内配对bootstrap；行间共享节目或说话人可能令行级bootstrap低估相关性，不代表跨seed方差或MDE门槛通过。

OpenLong宏分项：S 4.112956415% → 3.866368587%（收益+5.995391%），D 4.637961763% → 5.289582302%（收益-14.049718%），I 1.854628790% → 1.461738661%（收益+21.184300%）。补全候选SHA256为 `e17fe73b52b491e2ef5ae55c06518d078ea99d167fea42651584d729c73b00da`；每一行的原生n_ref/n_err均核对一致才补D/I/S。

四页PDF、Excel、配置diff、验证/reward图、CSV、完整证据及CI已推至 `boren-ms/asr-exp-results` 的 `longform-asr/runs/cnn-v1a1-openlong-rl-20261218/step200/`，commit `e0a1e4809bd001c697cb29819eda06ba0eb35b8b`，远端main SHA已核实，临时sparse clone已删除。报告来源为 `/tmp/cnn-v1a1-rl-prep-20261218/reports/step200-20261219-0006/`；复制产物逐文件hash一致，只修复Markdown表头并新增中文说明、CSV及二进制属性，不修改原始数值。原始大JSONL不提交结果仓库。

中期报告只比较已指定的seed/candidate端点；未取得旧v2d_eurs的运行history，不捏造第二个训练对照或跨run reward-core差。默认 Obsidian vault `/mnt/c/Users/boren/code/ASR-Research` 在本机不可用，未写入。

### 2026-12-19 step400 中期验证与归档

step400 的完整440行、精确完成marker和同step console均已确认，覆盖及参考identity与seed一致。原始候选SHA256为 `abc7235b1aaed20220a984244cae5951b9c2094771ea864ff25f36177ec112c6`；CPU逐行复算原生n_ref/n_err全部精确匹配，D/I/S补全SHA256为 `fcd953397f94c6c52430d08675a1a96173672b725b56756f4e322758890f7d88`。

| 口径 | WER seed → step400 | 收益 `1-B/A` | 配对收益95% CI |
| --- | --- | ---: | --- |
| E21 | 8.844848687% → 8.828437917% | +0.185540% | [-2.028448%, +2.248577%] |
| E22 | 9.693547337% → 9.880284614% | -1.926408% | [-3.732425%, -0.257751%] |
| CORAAL八subset宏 | 13.278244879% → 13.238040457% | +0.302784% | [-0.735640%, +1.295439%] |
| OpenLong三集宏 | 10.605546968% → 10.648920996% | -0.408975% | [-1.327658%, +0.449536%] |

10000次按语料及CORAAL八subset分层、parent行内配对bootstrap：E22收益CI落于退化侧，其余三项跨0，宏配对绝对WER差95% CI为[-0.0482542, +0.1383846] pp。宏分项：S 4.112956415% → 3.818984799%（收益+7.147453%）；D 4.637961763% → 5.393683989%（收益-16.294275%）；I 1.854628790% → 1.436252209%（收益+22.558508%）。行间节目/说话人相关性、跨seed方差及多次查看验证的多重比较仍未覆盖，不据此宣称确定因果收益。

step400 entropy为0.1084502265，平均输出8189.179545 → 7895.090909 tokens（缩短3.591186%），条内5-gram重复率3.340332%；watchdog未触发。主人已明确跑完823步，step400不因效果另做提前停止判断，仅既定保护条件可停。相对seed噪声、冲突mask净收益、MDE、历史bridge四项仍为“未满足，探索性”。最终必须先合并823步LoRA为HF，再作同口径OpenLong终评，不能用在线LoRA中期验证冒充HF结果。

四页中文PDF、Excel、验证/reward图、CSV、完整证据及CI已推至 `boren-ms/asr-exp-results` 的 `longform-asr/runs/cnn-v1a1-openlong-rl-20261218/step400/`，commit `3bfa5b5162287fe98027a249755362094ce10b4f`，已核实远端main SHA并删除临时sparse clone。报告源为 `/tmp/cnn-v1a1-rl-prep-20261218/reports/step400-20261219-0459/`；复制产物逐文件hash一致，仅修正Markdown表头并新增中文说明、CSV和二进制属性，不修改原始数值。原始大JSONL不提交结果仓库。

### 2026-12-19 step600 中期验证与归档

step600完整440行、精确完成marker及同step console均已确认，identity与seed一致。原始候选SHA256为 `41922a88ca43b31ad15554392b5de8206b21af0f457711bde5831a5d769ecca9`；CPU逐行复算原生n_ref/n_err全部精确匹配，D/I/S补全SHA256为 `f74fd061a69863a61bd3efcc28978f004a5e23c4b705f4fbbc4bc0fbe68ee5cf`。

| 口径 | WER seed → step600 | 收益 `1-B/A` | 配对收益95% CI |
| --- | --- | ---: | --- |
| E21 | 8.844848687% → 8.849299065% | -0.050316% | [-2.497777%, +2.108201%] |
| E22 | 9.693547337% → 10.036289108% | -3.535772% | [-5.913471%, -1.325080%] |
| CORAAL八subset宏 | 13.278244879% → 13.518462334% | -1.809105% | [-2.962967%, -0.718597%] |
| OpenLong三集宏 | 10.605546968% → 10.801350169% | -1.846234% | [-2.920288%, -0.844568%] |

10000次分层parent配对bootstrap：E22、CORAAL及宏的收益CI位于退化侧，只有E21跨0；宏配对绝对WER差95% CI为[+0.0911431, +0.3022814] pp。宏分项：S 4.112956415% → 3.804399313%（收益+7.502076%）；D 4.637961763% → 5.610438163%（收益-20.967754%）；I 1.854628790% → 1.386512693%（收益+25.240420%）。删除增加抵消替换及插入下降；节目/说话人相关性、跨seed方差及多次查看验证的多重比较仍未覆盖。

step600 entropy0.0998891145，平均输出7830.381818 tokens（比seed短4.381364%），条内5-gram重复率3.325756%；无watchdog触发。按主人决定继续823步，不因当前效果另作早停；四科学缺口仍“未满足，探索性”，终评仍须先合并HF再评。

四页中文PDF、Excel、图、CSV、完整证据及CI已推至 `boren-ms/asr-exp-results` 的 `longform-asr/runs/cnn-v1a1-openlong-rl-20261218/step600/`，commit `09fee2b79619285746be6a6f42a4fea1c80433ce`，远端main SHA已核实且临时sparse clone已删除。报告源为 `/tmp/cnn-v1a1-rl-prep-20261218/reports/step600-20261219-0956/`；四页PDF已渲染并视觉核验，复制源产物hash一致（Markdown表头格式修正除外），Excel/CSV/JSON数值同源。

### 2026-12-19 step800 中期归档与823步训练完成

step800报告已推至 `boren-ms/asr-exp-results` 的 `longform-asr/runs/cnn-v1a1-openlong-rl-20261218/step800/`，commit `0cf09d648ec133c478aa2913a0c2492d80a01f8a`，已通过远端main SHA核实并删除临时sparse clone。10000次分层parent配对bootstrap的收益95% CI：E21 [-0.965558%, +3.305523%]，E22 [-3.771860%, +1.061174%]，CORAAL [-3.258428%, -0.935150%]，OpenLong三集宏 [-1.969850%, +0.149808%]；只有CORAAL完全位于退化侧，其余跨0。宏分项：S 4.112956415% → 3.803295030%（收益+7.528925%），D 4.637961763% → 5.503022967%（收益-18.651754%），I 1.854628790% → 1.393786178%（收益+24.848240%）。本节仍为在线LoRA中期证据，不是HF终评。

2026-12-19 14:50:33 PST前台监控确认原Ray job `SUCCEEDED`、823/823且 `target_reached=true`；当时从pool分配开始累计167.2181363 GPU·h，未触发watchdog。final823的8个actor shard本机及blob尺寸逐一匹配，每片5204025141 bytes，latest checkpoint为823。step823原始验证440行，SHA256 `eade0709017ba85caa972deb95b2c5b9478019e4451a80c09902ad0f2da1954e`，coverage及参考identity与step0一致。

| 口径 | 在线LoRA WER seed → step823 | 收益 `1-B/A` |
| --- | --- | ---: |
| E21 | 8.844848687% → 8.755006676% | +1.015755% |
| E22 | 9.693547337% → 9.849348302% | -1.607265% |
| CORAAL八subset宏 | 13.278244879% → 13.831317884% | -4.165257% |
| OpenLong三集宏 | 10.605546968% → 10.811890954% | -1.945623% |

step823 entropy为0.1055493653，平均输出7796.938636 tokens，条内5-gram重复率3.257144507%；低熵单独出现未停训，另外三项联合保护及独立连续WER兜底均未触发。严格按主人决定跑满823步，没有在step400按效果提前停止。

终评正在另行执行，不用本表替代：已在CPU合并176对LoRA adapters（rank320、alpha640、scaling2），得到781个推理tensor，再包装为HF；check-load的missing/unexpected/mismatched/error均为0。HF模型SHA256为 `2877d736dfa81fdbf4170f9d44372376b6708c1345ac199741b8dbbafa48460b`，上传目标为原run的 `global_step_823/qwen_hf`。原seed模板额外的48个 `mtp.*` 权重不在训练checkpoint中；781个推理key的shape/dtype与模板一致，当前HF类忽略MTP、vLLM loader显式跳过MTP，且本配方MTP enable/train/rollout均为false，不启用新的推理路径。

已CPU解析并白名单检查两个HF `val_only`配置：仅变动model path、LoRA rank=0及派生alpha=0、val_only及实验/输出identity，不改解码、OpenLong、generated context或评分链。2026-12-19 15:01 PST先提交原seed HF复评 `cnn-v1a1-openlong-p3a-n1-20261218-1802-seedhf-openlong`，与候选HF顺序使用同一自有1×8 pool，继续以前台阻塞watchdog和原分配时刻执行300 GPU·h上限。HF上传全文件回读核验、候选HF复评、配对CI/D/I/S及最终pool暂停仍待完成；不宣称终评或资源回收已经完成。

### 2026-12-19 HF终评与资源回收

原seed HF复评 `cnn-v1a1-openlong-p3a-n1-20261218-1802-seedhf-openlong` 和先合并LoRA再评的候选 `cnn-v1a1-openlong-p3a-n1-20261218-1802-hf823-openlong` 均已 `SUCCEEDED`；W&B分别为 `tolp9x6a` 与 `auv0h1gr`。两次独立 `val_only` 的step0只是评测计数，不是新增训练或未达到823的训练失败。运行时选定配置逐项相同，仅模型路径与输出目录不同；两份明细均为440行、三集覆盖与参考identity一致。最终收益A改用同一HF推理口径的原初始checkpoint，不用旧v2d_eurs checkpoint，也不把在线LoRA的step0与独立HF混比。

| 口径 | HF终评 WER A → B | 收益 `1-B/A` |
| --- | --- | ---: |
| E21 | 8.847630174% → 8.751668892% | +1.084599% |
| E22 | 9.715630165% → 9.848025368% | -1.362703% |
| CORAAL八subset宏 | 13.290594345% → 13.830350062% | -4.061186% |
| OpenLong三集宏 | 10.617951561% → 10.810014774% | -1.808854% |

seed HF原始明细SHA256为 `388abf3f4d02236dc5d28781c55a0e7ad99e69cc37568fda1a068bcb6ace3108`，候选HF为 `d2ae181b3f781199e4306a90e4f60eca84425a67b2713c4854a4706e1d66b687`，已从blob回读并与节点完整artifact hash匹配。HF导出的16个文件逐一通过blob全量回读SHA256；8个源actor shard记录本机hash，LoRA合并PT的SHA256为 `7f83ecf5d2cc3a11420e7668a49b744c90cd5cfa8a5bb9c6484effd846cf6071`。外部先merge为PT再包装HF，因此包装阶段provenance里的 `lora_merge=null` 不代表未合并。

局部seed bridge：训练在线step0 → 独立seed HF，OpenLong宏绝对差为+0.012404594 pp，10000次分层parent配对95% CI为[-0.007162040, +0.035112118] pp。本次局部bridge不等于完整历史评测链校准；跨seed噪声、冲突mask/净收益、预注册门槛/MDE、完整历史bridge仍“未满足，探索性”。

候选HF平均输出7797.027273 tokens，比seed HF短4.792310%，条内5-gram重复率3.257020%；两个HF评测均无OOM/NaN/Inf。2026-12-19 15:48:16 PST，在核实全部GPU job终态、8GPU释放、HF与原生明细持久化后，只对原UID的自有pool `cnn-v1a1-rl-n1-critical` 设置 `spec.suspend=true`；kubectl确认pod已删除、CR仍为原UID且暂停，bls也确认不再占节点。按分配至确认pod删除计算，总计174.913354 GPU·h（包括CPU导出及两次HF评测的分配开销），低于300上限；未操作EUR或其他pool。

2026-12-19 16:23 PST已完成440行候选HF的逐条D/I/S复算，所有行的原生n_ref/n_err精确匹配；补全输出SHA256为 `1bfdab8c2ca7586f478ad6859c8f14f3145e9835a74805ef7b1a338b0cd39516`。10000次分层parent行内配对bootstrap得到下表；完整CI记录两份输入SHA，collector重新确定性复算全部D/I/S、WER和区间，并将完整快照绑定到报告，防止仅WER点估计相同的错误分项或区间混入。

| 口径 | HF终评相对seed收益95% CI | 替换率 A → B | 删除率 A → B | 插入率 A → B |
| --- | ---: | ---: | ---: | ---: |
| E21 | [-1.11055%, +3.00464%] | 3.288830% → 3.053794% | 4.158600% → 4.582221% | 1.400200% → 1.115654% |
| E22 | [-3.92117%, +1.24791%] | 4.415039% → 4.242854% | 2.489355% → 3.747059% | 2.811236% → 1.858112% |
| CORAAL八subset宏 | [-5.34266%, -2.85651%] | 4.625048% → 4.057665% | 7.285695% → 8.647805% | 1.379851% → 1.124881% |
| OpenLong三集宏 | [-2.91705%, -0.69565%] | 4.109639% → 3.784771% | 4.644550% → 5.659028% | 1.863762% → 1.366216% |

宏平均WER 10.617951561% → 10.810014774%（收益-1.808854%）；宏删除率收益为-21.842324%，替换率收益+7.905027%，插入率收益+26.695812%。即三集都呈现替换/插入下降但删除增加；本表只描述现象，不据此声称CNN参考风格或截断的因果机理。行级CI不覆盖节目/说话人相关性、跨seed方差或多次查看验证，四项科学缺口仍“未满足，探索性”。

正式结果已推送至 `boren-ms/asr-exp-results`，commit `e31761800691d5bc15e76a33f889c42e88c3e257`，目录 `longform-asr/runs/cnn-v1a1-openlong-rl-20261218/final-hf823/`；远端main SHA已核实。包含5页中文PDF、3张Excel表（含公式的实验行视图）、完整表图/轨迹/reward-core、CSV、输入SHA及CI、HF导出和pool回收receipt、复现脚本。全部5页已渲染并检查contact sheet，密集D/I/S页全分辨率可读，Excel 5/17/3行及全部分项与CI/公式求值核对通过。临时sparse clone推送核实后删除。

seed HF首个监控包装因临时路径不存在而失败，随即以内存执行已审脚本恢复，job未重启；后续监控读取完整Ray日志。最终辅助脚本29项CPU回归通过（主worker1.336秒，独立Codex1.355秒），独立复审关闭CI绑定、receipt复制、敏感发布顺序/路径和原子不覆盖发布问题，无新增可复现缺陷；未做线上真实故障注入，不能宣称验证了全部真实停止路径。Actions仍禁用、人类逐行review和亲自测试仍待主人安排，Draft PR不合并。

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

已提交准备 commit `7c34967206cf3fa018da09abdffcb3cbae74d1e6` 并按主人授权开 Draft PR #43。仓库 Actions 被禁用，手动 dispatch 返回422，因此不能宣称远端 checks 通过；本地运行完全相同 ASR speedup CPU workflow 清单，497 passed、7 warnings、73.63 s，日志为 `/tmp/cnn-v1a1-rl-prep-20261218/workflow-local-tests.log`。独立 Codex review 于17:18 PST关闭唯一行数护栏 P2，17:29 PST复审单节点和step0两项新增设置，无阻塞，最窄6 passed、74 deselected、10.28 s；这不替代正式数据核验、运行时容量或人类签核。已检查本 fork 及上游 open PR；本 fork #38 负责数据生产与评测配置，本变更不重复该实现。没有关联 issue，不编造编号。人类提交者仍须理解、逐行复核并亲自测试，主人安排；未经人类签核不合并。全文和实现使用 AI assistance。
