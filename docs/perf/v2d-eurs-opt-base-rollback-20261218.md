# gspo_base 回退与 opt_base 实验审计

Last updated: 12/18/2026

归属：研究线 `v2d-eurs-efficiency`。报告时间：2026-12-18 14:11:37 PST。全文时间为西雅图时间（PST），收益统一为 `1 − B/A`。

## 决定、提交与边界

- 主人 12-18 决定：撤销共用 `gspo_base` 的提速默认值，保留 `opt_base` 和显式提速的 `v2d_eurs_fast`，不开 PR，直接推送 `boren/main_2611_dev`。
- 配置实现提交：`30df3950f280736040ee118719c0cca3720c6d5b`；开发基线：`26252aec4051257eaee24879485d1e9c591e4f78`。修改前已 `git fetch origin`、`git pull --rebase origin boren/main_2611_dev`。
- 原因：换 seed 复跑第 1200 步 OpenLong 8.586% → 9.314%（收益 −8.48%）。本次只分离配置归因，不将该差异归因为 seed 或提速实现。
- `gspo_base → base`；`fast → v2d_eurs → … → gspo_base → base`，同时 fast 自身显式写入 `opt_base` 的全部提速 key。`opt_base.yaml` 未改。
- 在跑训练、评测、pool 与 job 均未修改、停止或重启；不使用 GPU，不创建远程文件。Ray、effective config、源码状态查询均在相应远程节点执行；本地仅分析输出和 Git 快照。

## Hydra 完整逐 key 核对

方法：分别 `git archive ce0a0a550`、`git archive a36ab36` 到隔离目录，与修改后的工作树分别启动独立 Python 进程；设置每个快照自己的 `PYTHONPATH=plugins/phimm/src:.`，避免 Hydra searchpath 串用。递归读取所有 `config/**/*.yaml` 的 `defaults`，沿依赖图反向收集 `gspo_base` 及全部后代。每项用 `initialize_config_dir(config_dir=<快照>/plugins/phimm/src/recipe/phimm/config, version_base=None)`、`compose(config_name=<相对名称>)`、`OmegaConf.to_container(resolve=True, throw_on_missing=False)`；注册与项目测试一致的 `eval` resolver。随后递归比较整个 dict 的键集合、列表长度/顺序与叶值，不仅比较提速白名单。

- 共发现 57 个依赖节点；56 个完整解析成功，1 个是单独解析时缺少数据占位的抽象模板。三份快照节点集合相同。
- 普通 `v2d_eurs` 及其余普通后代对 `ce0a0a550fcd6bd162ae3d8d950ace0caf20c737`；fast 单独对 `a36ab36df5042aa04fe813f7b2179a3413523b4b`。
- **原始完整配置并非完全一致**：全部 56 个可解析节点恰有同样两条键新增，都是 PR #33 的 schema 扩展：`actor_rollout_ref.model.freeze_modules` 和 `critic.model.freeze_modules`，旧版键不存在，新版值均为 `null`。没有删改该独立功能来伪造一致。
- 下表 `D2` 明确表示上述两个完整 key 的新增差异；不是忽略差异后宣称原始全等。只在另一次对照中删除这两个已列出的新增空字段后，56 项全部逐 key 一致，提速相关设置无遗漏差异。
- fast 在 `ce0a0a550` 与 `a36ab36` 两份快照之间完整解析一致，因此保留了原 P3-A/seed1000 复跑所用 fast 的全部配置语义；当前与它们仍有前述两条 schema 差异。seed1000 的命令行 seed、总步数、日志和 trace 路径覆盖独立于本次 YAML 修正，未修改。
- 抽象模板 `eur_changed_base` 三版均报 `Interpolation key _eur_changed_train not found`，完整 key 为 `data.train_data[0]`；不能将不可解析模板记为验证通过。它的具体数据后代均在下表逐项解析。

下表配置名均相对 `plugins/phimm/src/recipe/phimm/config/`，省略 `.yaml`；D2 已逐 key 定义，其他差异为空。

| 配置 | 对照 tree | 原始完整比较 | 仅排除 D2 后 |
|---|---|---|---|
| `v2611_dev/ctx_display/remax_2611s3a_enhc_1k_rs23` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_enhc_1k_rs23_hard` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_enhc_1k_rs23_hard_identity` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_tier1_100k_rs23_snrn5p5` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_tier1_25k_rs23_snrn5p5_meetings` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_tier1_5k_rs23_snrn5p5` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/ctx_display/remax_2611s3a_tier1_5k_rs23_snrn5p5_meetings` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/eur_changed_base` | `ce0a0a550` | 三版均缺 `_eur_changed_train` | 不适用 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_hard` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_hard_v2` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_snrn5p10` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/fisher/remax_sr441_v0` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/gspo_base` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_b2_2nd33_lf_only` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_b2_2nd33_only` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_eur_changed_euros` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_eur_changed_original` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_cm23_v1` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_rm23_cm23_sc23_v1` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_rm23_sc23_v0` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_rm23_sc23_v0a` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_rm23_v1` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_bs64` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_clip10x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_cos` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_dsp` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_lr2x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0a` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0b` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v0c` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v1` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v1a` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a1` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a_earnings_fixenc_s100` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a_enhc_1k_rs23` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2b` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2c` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2c_snrn5p5` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_fast` | `a36ab36` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v3` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v4` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_v4a` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_sc23_v0d` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_v0d_rs2_2x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_v0d_sc2_2x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_v0d_sc3_2x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_v0d_sc4_2x` | `ce0a0a550` | 不一致：D2 | 一致 |
| `v2611_dev/earnings/prompt_ctx/remax_2611s3a_v0d_sc5_2x` | `ce0a0a550` | 不一致：D2 | 一致 |

## 实验清单：确实保留 opt_base 提速设置

盘点窗口按主人给定的 12-18 约 12:13 PST 至本次采样；Git 中 a36ab36 的 author/committer 时间都是 12:11:25 PST，不能拿这个时间冒充已独立核实的 GitHub 合并时间。对窗口前已启动、窗口内仍在跑的 fast 复跑也单独列入，避免把既有显式提速误判为共用父配置污染。

| run / 计划 experiment_name | 配置名与继承路径 | 采样状态 | 开训/准备时间（PST） | 提交时 commit / 准备源码 |
|---|---|---|---|---|
| `opd2b_opd_v1` | `v2611_dev/opd2b/opd → common → opt_base → base` | 准备，尚无训练 Ray submission；计划 `longform-e3-n1-critical`，当时该节点仍在 baseline 评测 | 未开训；配置提交 12-18 13:48:46 | 未提交训练；准备源码 `4b19f6a655918109f3f831e79535a13e628faa68`，main base `26252aec4` |
| `opd2b_rl_v1` | `v2611_dev/opd2b/rl → common → opt_base → base` | 准备，`remax-segcf-n0-n1-critical` Ray jobs 为 `[]`，已在节点完整解析两组配置 | 未开训；配置提交 12-18 13:48:46 | 未提交训练；准备源码 `4b19f6a655918109f3f831e79535a13e628faa68`，main base `26252aec4` |
| `cnn_session_v1a` | `v2611_dev/eval/eval_cnn_session_v1a → opt_base → base` | 准备评测，`val_only=true`，不是已开训 run；未发现对应 Ray submission | 未提交评测/训练；配置提交 12-18 13:49:15 | 未提交 job；准备源码 `2728a82ea185aee5b7b8d49051e895ad7847ce34`，分支 `exp/cnn-longform` |
| `cnn_chunk60_90_v1a` | `v2611_dev/eval/eval_cnn_chunk60_90_v1a → opt_base → base` | 准备评测，`val_only=true`，不是已开训 run；未发现对应 Ray submission | 未提交评测/训练；配置提交 12-18 13:49:15 | 未提交 job；准备源码 `2728a82ea185aee5b7b8d49051e895ad7847ce34`，分支 `exp/cnn-longform` |
| `v2deff_p3a_seed1000_20261218b` | `remax_2611s3a_org_sc23_v2d_eurs_fast → v2d_eurs → v2d → … → gspo_base → base`，**启动时 fast 自带显式提速，并非从 opt_base 继承** | `RUNNING`，`b3-tokmean-n2-critical`；窗口前启动，窗口内继续 | 12-18 03:28:48 | `ce0a0a550fcd6bd162ae3d8d950ace0caf20c737`；当前节点 HEAD 和原实验报告相互印证 |

上述四个准备配置均完整 Hydra 解析确认：LoRA merge=true，actor/ref offload=false，max_num_seqs=128，compilation mode=3，val_batch_size=512，三个 env 开关均为字符串 1；max_num_batched_tokens 保持 `32 × max_model_length`。OPD 是远程准备节点解析，CNN 是对应 Git 快照的本地 CPU 解析并与远程读取的 YAML 对照；CNN 节点在第二次查询前已由其他工作流暂停，没有恢复它。**此次 gspo_base 回退不会改变这些直接 opt_base 后代，也不会改变已加载配置的训练。**

本机所有 `refs/heads` 的已提交配置中，除 gspo_base 外直接引用 `/v2611_dev/opt_base@` 的只有 CNN 两份 v1a 配置及 OPD common；本次按这些真实源码引用调查，没有仅按研究线名称推断继承关系。

## 排除项：不能误报为仍使用 opt_base 提速

| run / submission_id | 配置、继承与有效值 | 状态 | 开训/提交时间（PST） | 提交时 commit |
|---|---|---|---|---|
| `remax_2611s3a_b2_2nd33_lf_di_only_20261218_r1`，experiment_name 无 `_r1` 后缀 | `remax_2611s3a_b2_2nd33_lf_only → gspo_base → opt_base → base`，**启动覆盖已恢复全部提速 key**：seq32/mode0/merge=false/offload=true/val256/三个 env 删除 | `RUNNING`，`remax-b2-2nd33-lf-n1-critical` | 12-18 13:19:59 | `9175ba257d2e9f52730ccfcc5e94a873505af94e`，Ray entrypoint 有 HEAD/clean/hash 断言，effective config 已复核 |
| `remax_2611s3a_b2_2nd33_lf_di_only_20261218_dryrun_r3_r1` | 同上，effective config 同样已恢复全部提速 key | `STOPPED` | 12-18 12:13:01 | entrypoint 固定 `ce0a0a550fcd6bd162ae3d8d950ace0caf20c737`；此轮处在更新 a36 前的准备期 |
| `remax_2611s3a_b2_2nd33_lf_di_only_20261218_dryrun_r4_r1` | 同上，effective config 同样已恢复全部提速 key | `SUCCEEDED`，两步 dry-run | 12-18 12:18:50 | `a36ab36df5042aa04fe813f7b2179a3413523b4b`，entrypoint 固定 HEAD |
| `remax_2611s3a_b2_2nd33_lf_di_only_20261218_parity_r1_r1` | 同上，effective config 同样已恢复全部提速 key | `STOPPED`，诊断，不是正式训练 | 12-18 12:53:18 | `9175ba257d2e9f52730ccfcc5e94a873505af94e`，entrypoint 固定 HEAD |
| `remax_2611s3a_b2_2nd33_lf_di_only_20261218_parity_r2_r1` | 同上，effective config 同样已恢复全部提速 key | `STOPPED`，诊断，不是正式训练 | 12-18 13:11:24 | `9175ba257d2e9f52730ccfcc5e94a873505af94e`，entrypoint 固定 HEAD |
| `cnn-seed-stratified-20261218` | 临时 `seed_effective_long`，从历史 seed effective config 固化；seq1/mode0/merge=false，三个 opt env 均不在配置中 | `FAILED`，推理审计，不是 CNN v1a 配方 | 12-18 13:28:59 | `f0ce5cfbabeb73adc77366d1863714259d8e6a84`，13:27:30 bpush receipt |
| `cnn-seed-stratified-20261218-r2` | 临时 `seed_effective_long_r2`，同上 | `FAILED`，推理审计 | 12-18 13:36:13 | `944e85f69c20de5f1dc5d3e3a3d84838aa966953`，13:35:41 bpush receipt |
| `cnn-seed-stratified-20261218-r3` | 临时 `seed_effective_long_r3`，同上 | `SUCCEEDED`，推理审计；之后节点已 Paused | 12-18 13:50:00 | `2728a82ea185aee5b7b8d49051e895ad7847ce34`，13:49:21 bpush receipt |
| `segcf_rml_pilot_n2_k20b128_20261218` | `remax_2611s3a_org_rmlrs20_v2d_eurs_segcf_a0_b128_noctx`；effective 为 seq32/mode0/merge=false/val256，无三个 opt env | `SUCCEEDED`，两步 pilot | 12-18 12:31:21 | 提交时 HEAD 未留可验证 receipt；当前节点为 `ac3c4240c6afd618d2ffbb2639060ec69ea474f1`，不将当前 HEAD 冒充提交 commit |
| `segcf_rmlrs20_n2_b128_20261218`，experiment_name `N2-rmLrs20-b128-20261218` | 同上，effective 为原提速值 | `RUNNING`，`remax-segcf-n0sc4-n1-critical` | 12-18 12:48:10 | 提交时 HEAD 未独立确认；当前节点 `ac3c4240c6afd618d2ffbb2639060ec69ea474f1` |
| `opd2b-student142000-baseline-20261218` | `eval_opd2b_baseline`，effective 为 seq32/mode0/merge=false/val256，无三个 opt env | `RUNNING`，baseline 评测，不是 opd2b_opd_v1 或 rl_v1 | 12-18 13:34:28 | `7d77036d1fa1d5034e6c6ae8315fc6ba45771b9a`，与 baseline 记录及当前 HEAD 相符 |

旧组 b2 的并发 greedy 等代码行为仍可来自 PR #23；“恢复 opt_base 提速 key”不表示回滚生产代码或证明串并行随机轨迹等效。本次没有处理这些独立因素。

## 来源、覆盖范围与限制

- 起始只读 Brix 清单：`picker brix pools -a -c prod-westus2-cw-6 -n boren`。对当时 15 个 Ready pool 分别经 `picker brix ssh ... -- bash -l -c ...` 请求节点内 `http://127.0.0.1:8265/api/jobs/`；不使用本地端口转发或本地连接远程 Ray。
- 13 个节点返回可用 Ray jobs；`seed-s3v2-openasr-n1-critical`、`s3a-v2c-snrn5p5-n4-critical` dashboard 不可达。未为了查盘启动任何 Paused pool，因此**这是已发现/可读证据的清单，不保证覆盖已清理 Ray 历史、Paused pool 的离线 job 或未提交的私有准备配置**。
- Ray 类型为 DRIVER 的 submit 包装器与同 submission 的 SUBMISSION 记录不重复记为两个实验。时间来自 `start_time` UTC epoch 转 `America/Los_Angeles`，不是拿 effective config 文件 mtime 冒充开训时间；未提交者明确写未开训。
- 对 7 个相关 Ready 节点读取 `/root/checkpoints/*/*/effective_config.yaml`、当日 `outputs/*/.hydra/config.yaml`、当前 Git HEAD 和指定准备 YAML，记录完整来源路径。每个参数摘要只读取白名单字段，不读出凭据。
- b2 提交 commit 优先使用 Ray entrypoint 的固定 HEAD 断言；CNN seed 各轮使用各自提交前 bpush receipt，不用后来更新的 HEAD 倒填。没有历史证据的条目已明确标为未知。
- 采样证据保存在本机 `/tmp/opt-base-audit/`、`/tmp/opt-base-jobs-*.txt`、`/tmp/opt-base-effective-*.json`、`/tmp/opt-base-direct-branches.txt`；比较脚本 `/tmp/opt_base_audit.py`、远程只读收集脚本 `/tmp/opt_base_remote_audit.py`。这些是本次本机证据位置，不是远程新增文件。
- b2 恢复项旁证：`/home/boren/code/asr-exp-results/reports/2026-12/b2-2nd33-lf-di-only-20261218/README.md` 及其 evidence；P3-A 复跑旁证：`/home/boren/code/asr-exp-results/v2d-eurs-efficiency/report.md`。

## 验证与待主人决定

`PYTHONPATH=plugins/phimm/src:. /tmp/v2d-eurs-speedup-venv/bin/python -m pytest plugins/phimm/tests/test_native_recipe.py -q --disable-warnings`：74 passed。补强 fast 测试时曾因过早 resolve 固化实验输出路径而出现 1 failed，已改为先归一化名称/提速 key 再整体 resolve，最终复跑结果以该通过记录为准。`git diff --check` 通过。

提交前完整 pre-commit 已执行：Ruff check/format、mypy、生成配置、docstring、device API、DataProto、命名、uv 分支检查及 compileall 均通过；三个全仓检查被既有问题阻断：`check-docs-time-info` 有 5 份旧文档缺 Last updated，`check-license` 在既有 `.github/skills/openasr-report/tests/test_build_openasr_xlsx.py` 报缺 license，`validate-structure` 报既有 `tests/skills` 和 `tests/recipe` 目录不在 allow-list。未改无关文件；仅为这两次获准直推提交设置 `SKIP=check-docs-time-info,check-license,validate-structure`，不将其写成全仓检查通过。此次代码与报告使用 AI 辅助完成；仍需人类审阅并理解变更。

需要主人决定的不是在跑作业的自动回滚，而是是否调整 OPD/CNN 显式选择的 opt_base 配置、是否另做 seed 对照，以及是否接受 PR #33 两个新增空 schema 字段导致的字面不一致。本次没有越权删字段、改研究线或调整任何训练。
