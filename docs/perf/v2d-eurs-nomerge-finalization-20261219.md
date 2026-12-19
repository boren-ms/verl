# v2d_eurs no-merge 默认配置收尾审计

Last updated: 12/19/2026

归属：`v2d-eurs-efficiency`。报告时间：2026-12-19 14:46 PST；全文时间为西雅图时间（PST），错误率及速度收益均为 `1 − B/A`。

## 授权、基线与边界

- 主人于 2026-12-19 14:36 PST 批准这次小改动直接提交到 `boren/main_2611_dev`，不开 PR，不使用 force-push。
- `git fetch origin boren/main_2611_dev` 后的 base commit：`d7562143840bb6a095a4aa114326139e558b777e`。工作基于该精确快照，没有另做 clone；对照仅用 `git archive` 提取配置和 Hydra searchpath 到 `/tmp/v2d-finalize-base`。
- `config/v2611_dev` 的真实根目录为 `plugins/phimm/src/recipe/phimm/config/v2611_dev`。只将 `opt_base.yaml` 和 `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_fast.yaml` 的 `actor_rollout_ref.model.lora.merge` 从 true 改为 false，并恢复 `earnings/prompt_ctx/gspo_base.yaml` 继承 `opt_base`；其余 P3-A 设置不变。
- 更新对应配置回归测试和推荐文档；没有向任何训练节点同步源码，没有修改、停止或重启任何训练 job 或 pool。
- 本次由 AI 辅助实施；主人批准直推并不替代对每一行变更和测试证据的人类审阅。

## Hydra 核对方法

在独立进程中分别使用 base 和工作树的 `PYTHONPATH=plugins/phimm/src:.`，避免 Hydra 插件 searchpath 串用。以 `initialize_config_dir`、`compose` 和项目测试相同的受限 `eval` resolver 加载配置，再用 `OmegaConf.to_container(resolve=True, throw_on_missing=False)` 展开完整字典，递归比较所有 key、列表元素和叶值，不仅比较性能白名单；未排除任何 schema 字段。

临时复核脚本为 `/tmp/v2d-finalize-compose.py`、`/tmp/v2d-finalize-diff.py`，完整结果为 `/tmp/v2d-finalize-before.json`、`/tmp/v2d-finalize-after.json`、`/tmp/v2d-finalize-diff.json`。这些是本机证据位置，不是训练节点上的新增文件。

## Diff 1：fast 与真实 no-merge run

真实来源：`/home/boren/code/asr-exp-results/v2d-eurs-efficiency/runs/v2deff_abl_nomerge_seed1000_20261218/effective-config.yaml`；同时读取同目录的 `submit-command.json`，其中源码为 base commit `d7562143840bb6a095a4aa114326139e558b777e`。未用重新生成的配置冒充历史 effective config。

**先说明字面差异**：不加启动覆盖的 fast YAML 与实际 seed1000 run 不是仅 run 名/路径不同；真实 run 曾指定 seed、日志和 1367 步截断。下表完整列出原始解析的 13 个差异。令 `R=v2deff_abl_nomerge_seed1000_20261218`、`F=remax_2611s3a_org_sc23_v2d_eurs_fast`；远程输出根为 `az://orngwus2cresco/data/boren/outputs/v2611`。

| key | 真实 effective config | 未加覆盖的 fast |
|---|---|---|
| `actor_rollout_ref.rollout.disable_log_stats` | false | true |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.seed` | 1000 | 0 |
| `actor_rollout_ref.rollout.seed` | 1000 | 0 |
| `actor_rollout_ref.rollout.trace.experiment_name` | R | F |
| `asr.expected_training_steps` | 1367 | 2734 |
| `asr.validation_remote_dir` | 远程输出根/R/val_data_gen | 远程输出根/F/val_data_gen |
| `data.seed` | 1000 | null |
| `ray_kwargs.ray_init.runtime_env.env_vars.ASR_GEN_TRACE_DIR` | /root/v2deff_trace/R | 未设置 |
| `trainer.default_hdfs_dir` | 远程输出根/R | 远程输出根/F |
| `trainer.default_local_dir` | /root/checkpoints/v2611/R | /home/boren/checkpoints/v2611/F |
| `trainer.experiment_name` | R | F |
| `trainer.total_training_steps` | 1367 | 2734 |
| `trainer.validation_data_dir` | /root/checkpoints/v2611/R/val_data_gen | /home/boren/checkpoints/v2611/F/val_data_gen |

为比较同一个实验条件，重放原始 `submit-command.json` 中的以下非身份覆盖，**不添加 merge 覆盖**，因此 merge=false 必须由新的 YAML 提供：

```text
data.seed=1000
actor_rollout_ref.rollout.seed=1000
actor_rollout_ref.rollout.disable_log_stats=false
trainer.total_training_steps=1367
asr.expected_training_steps=1367
trainer.logger=[console,wandb]
+ray_kwargs.ray_init.runtime_env.env_vars.ASR_GEN_TRACE_DIR=/root/v2deff_trace/recipe-check
```

重放后的完整 diff **恰有 7 个字段，全部为 run 名或路径**，即上表中的 `actor_rollout_ref.rollout.trace.experiment_name`、`asr.validation_remote_dir`、`ray_kwargs.ray_init.runtime_env.env_vars.ASR_GEN_TRACE_DIR`（新值为 `/root/v2deff_trace/recipe-check`）、`trainer.default_hdfs_dir`、`trainer.default_local_dir`、`trainer.experiment_name`、`trainer.validation_data_dir`。没有额外训练、性能或 schema 差异；本机 HOME 与训练节点 HOME 的不同明确计入路径差异。没有为了通过核对而改变通用配方的 seed、日志或训练预算。

另外，新的 fast 相对本次 base 的完整解析 diff 只有一项：`actor_rollout_ref.model.lora.merge: true → false`。

## Diff 2：普通 v2d_eurs 相对 base

目标为 `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs.yaml`。下列为全部 **9 个**有效值变化，均来自恢复 P3-A 提速继承：

| key | base | 本次 |
|---|---|---|
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` | true | false |
| `actor_rollout_ref.actor.fsdp_config.param_offload` | true | false |
| `actor_rollout_ref.ref.fsdp_config.param_offload` | true | false |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode` | 0 | 3 |
| `actor_rollout_ref.rollout.max_num_seqs` | 32 | 128 |
| `data.val_batch_size` | 256 | 512 |
| `ray_kwargs.ray_init.runtime_env.env_vars.ASR_PREPROCESS_CACHE` | 未设置 | 字符串 `1` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF` | 未设置 | 字符串 `1` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES` | 未设置 | 字符串 `1` |

`actor_rollout_ref.model.lora.merge` 在 base 的普通配方就已经是 false，本次仍为 false，因此不能冒充第 10 个值变化。`max_num_batched_tokens` 表达式由 `max_num_seqs × max_model_length` 改为 `32 × max_model_length`，完整解析值前后均为 155648；`trainer.test_freq` 前后均为 200。除以上 9 项外，整份有效配置无差异。

## 在跑和排队 run 的只读核对

2026-12-19 14:39–14:44 PST 先运行 `zsh -ic bls`，取得 `prod-westus2-cw-6/boren` 的活跃 pod 和包含队列的 Brix pool 清单。随后通过 `picker kubectl exec ... -c main -- python -c ...` 只读查询 12 个 pool 的 head pod：直接 HTTP 读取各自 Ray dashboard 的 `/api/jobs/`，不调用 `ray.init`，避免产生新的 DRIVER 记录；核对 SUBMISSION 的 entrypoint、状态、pod 固定 commit 注解和节点当前 HEAD。

发现 11 个 RUNNING SUBMISSION、0 个 PENDING SUBMISSION，Brix 无 Waiting / Pending / Queued pool；14:45 PST 在提交前重新执行 bls 和全部 Ray/HEAD 查询，结论不变，最新 bls 输出为 `/tmp/v2d-bls-final.txt`。以下短 commit 均保留精确原始值于 `/tmp/v2d-finalize-jobs.json`；配置名均取自真实 entrypoint，而非按 pool 名猜测。

| pool（省略末尾 `-critical`） | RUNNING submission | 配置路径/名称 | commit 证据 |
|---|---|---|---|
| `b3-tokmean-n2` | `v2deff_ctl_v2deurs_seed1000_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs` | pod 固定和 HEAD 均为 `785a86822` |
| `cnn-v1a1-rl-n1` | `cnn-v1a1-openlong-p3a-n1-20261218-1802` | `earnings/prompt_ctx/remax_2611s3a_cnn_v1a1_chunk60_90` | pod 固定和 HEAD 均为 `037971049` |
| `longform-e4-n1` | `opd2b-opd-x4-v1-20261218` | `opd2b/opd_x4` | pod 固定 `f3100beed`；当前 HEAD `bb2395f02`，不将当前 HEAD 冒充提交时 commit |
| `remax-b2-2nd33-lf-n1` | `remax_2611s3a_b2_2nd33_lf_di_only_20261218_r1` | `earnings/prompt_ctx/remax_2611s3a_b2_2nd33_lf_only` | entrypoint 固定 HEAD 断言为 `9175ba257`，与当前 HEAD 相同；pod 初始为 `00f6706d2` |
| `remax-segcf-a1-n1` | `v2-s300-seed1-20261219-r3` | `moss/window_vote_v2` | pod 固定 `811721a3d`；当前 HEAD `ccc95aac5`，不将当前 HEAD 冒充提交时 commit |
| `remax-segcf-n0rs6-n1` | `segcf_rmlrs10_n2_b128_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs10_v2d_eurs_segcf_a0_b128_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |
| `remax-segcf-n0sc4-n1` | `segcf_rmlrs20_n2_b128_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs20_v2d_eurs_segcf_a0_b128_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |
| `remax-segcf-n1rs6-n1` | `segcf_rmlrs10_n0_b80_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs10_v2d_eurs_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |
| `remax-segcf-n2rs6-n1` | `segcf_rmlrs20_n2_b44_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs20_v2d_eurs_segcf_a0_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |
| `remax-segcf-n2sc4-n1` | `segcf_rmlrs10_n2_b80_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs10_v2d_eurs_segcf_a0_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |
| `s3a-cpeval-base4c-s200-n1` | `segcf_rmlrs10_n0_b128_20261218` | `earnings/prompt_ctx/remax_2611s3a_org_rmlrs10_v2d_eurs_b128_noctx` | pod 固定和 HEAD 均为 `ac3c4240c` |

`seed-s3v2-openasr-n1-critical-0` 的 Ray dashboard 为 9209，SUBMISSION 无 RUNNING/PENDING；pod 初始 commit 为 `90457c486`，当前 HEAD 为 `a4292dfaf`。`rcall-user-rsync` 处于 ImagePullBackOff，是传输辅助 pod，不是训练 run。运行节点上没有执行 fetch、pull、checkout、bpush 或任何源码写操作。

**结论**：没有发现会因本次提交而改变配置的在跑或已排队 run。部分 run 的配方在未来更新代码并新启动时会继承新默认值，但现有进程已从上述独立远程源码快照加载配置，推送主线不会改写它们；没有待启动的 Ray submission 或 Brix 排队 pool 会在这次推送后读取浮动主线。原配置 seed1000 对照继续使用 `785a86822fcd6c354977b7bf051f760684e4523b`，没有中断它。对于 OPD/MOSS，只报告核实到的 pod commit 和当前 HEAD，未声称找到了历史提交时 commit；这不影响“未同步其源码、无待排队 job”的结论。

## 测试

复用已有 `/tmp/v2d-eurs-speedup-venv`，不下载 GPU 依赖：

```bash
PYTHONPATH=plugins/phimm/src:. uv run --no-project --python /tmp/v2d-eurs-speedup-venv/bin/python -m pytest plugins/phimm/tests/test_native_recipe.py -q --disable-warnings
```

结果：**74 passed in 65.32s**。覆盖 4 个 `gspo_base` 后代的提速/no-merge 默认值、`opt_base` 仅添加性能 key、fast 除实验身份和 test_freq 外与普通配方完整一致，以及原始 `base` 仍保留 offload/seq32/mode0 的回归约束。`git diff --check` 通过。

提交前对本次 6 个变更文件运行完整 pre-commit。Ruff check/format、mypy、生成配置、docstring、device API、DataProto、命名、uv 分支检查和 compileall 均通过；以下全仓检查被 base 已有问题阻断，未改动这些无关文件，也不将结果表述为全部通过：

- `check-docs-time-info`：5 份既有文档缺 Last updated，与 12-18 审计相同。
- `check-license`：在既有 `plugins/phimm/scripts/prepare_quartr_fy27_lf10m.py` 报缺 license。
- `validate-structure`：既有 `tests/skills` 和 `tests/recipe` 目录不在 allow-list。

为执行主人批准的直推，仅在本次 commit 命令设置 `SKIP=check-docs-time-info,check-license,validate-structure`；不修改仓库 hook 配置。完整输出保存在 `/tmp/v2d-finalize-precommit.log`。
