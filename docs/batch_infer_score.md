# 批量识别与 evaluation 打分

Last updated: 12/15/2026（西雅图 PST，UTC-8）

## 范围与入口

初始基于 `origin/boren/main_2611_dev` 的 `b95a1f169ce983c401932049bcf5459a6894d10c`，现已 rebase 至 `fdb17836a272da9b87459bf250eb0a4038eccbb2`；入口为 `recipe.phimm.tools.batch_infer_score`，配置为 `plugins/phimm/src/recipe/phimm/config/batch_infer_score.yaml`。不启动 trainer，不修改 rollout/scorer；一次执行依次完成识别、逐样本打分、分片发布。本文件描述确认后的精简实现；以下报告时间均为西雅图 PST（UTC-8）。

只在专用远程 GPU 节点运行，本机仅编排与轻量单测。以下命令在远端 repo、已注册的兼容 Python/vLLM 环境内执行：

```bash
OMP_NUM_THREADS=1 nice -n 10 python -u -m recipe.phimm.tools.batch_infer_score \
  actor_rollout_ref.model.path=/verified/merged/checkpoint \
  batch.dataset_yaml=plugins/phimm/src/recipe/phimm/config/data/train_data/offline_audio/split/fisher_org.yaml \
  +reward_map.fisher_org=val_openasr_en \
  batch.output_dir=/root/data/batch-infer-score/fisher \
  batch.shard_size=256 batch.concurrency=64 \
  trainer.n_gpus_per_node=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

- 数据 YAML 使用现有 `ASRDataset` 的加载和 prompt transforms；直接取原始物理行，不把同 parent 的多行合并。音频列表仍在单行内依原顺序逐段生成，reward 对完整 ref 打分；不支持 context-aware history。
- parquet 使用 `batch.parquet_files='[/path/input.parquet]'`，不得同时设置 `batch.dataset_yaml`。parquet 要求 verl-format 字段：`prompt`、`audio_path`、`reward_model.ground_truth`、`data_source`、可选 `extra_info`。
- 也可直接用 Hydra 的 `data.val_data` 指定现有配置内容。`batch.limit=64` 取原始顺序前 64 行；默认 `-1` 全量。
- 模型插件沿用 evaluation 的 `hf_qwen35_audio`；TP、生成长度、stop/no-repeat、`val_kwargs` 等用现有 `actor_rollout_ref` 覆盖。只支持 merged checkpoint、单次生成，不保存 token IDs。
- GPU 数必须整除 TP；内部 DP=PP=1，外部 replica 数为 GPU/TP，分片按 `shard_id % replicas` 分配。仅支持单节点，无额外 launcher。`batch.concurrency` 是进程级在途样本数，CPU 音频处理与打分线程上限为 2。
- 默认 greedy、固定逐样本 seed，`full_determinism=false` 沿用 evaluation：当前 vLLM 的 GDN_ATTN 明确不支持 batch-invariant 模式。续传一致性要求相同模型、硬件/软件、TP/replica 拓扑与配置；严格逐条验证使用 `rollout.max_num_seqs=1` 固定引擎调度，不承诺跨环境或任意并发 bitwise 一致。连接现成 Ray 集群加 `+ray_kwargs.ray_init.address=auto`，不得连接有训练任务的集群。

## 输出与续传

每片为 `part-000000.jsonl`，每行包含：`sample_id`（从 0 开始的稳定物理行号）、`source_id`、`data_source`、`audio_path`、实测 `audio_duration`（秒）、原样 `ref`、`raw`、`cleaned`、`scores`。单音频 raw 为字符串，音频列表 raw 为有序字符串列表；cleaned 是 `get_hyp_text` 去语言头/TXT 等标记后的合并文本，**不是 normalizer 后文本**。

打分直接调用 `score_response(config, row, texts, extra_info=...)`：与 `main_asr_eval` 一样保留 raw 分段给 scorer，scorer 内部执行自己的去标记和 normalization，避免提前抹掉语言/格式信息导致 reward 改义；cleaned 保存对应的去标记视图。逐样本按原 `data_source`、`reward_map`、`rewards` 及 kwargs 路由，保存返回的全部分项；无额外 scorer 或自写映射表。

输出目录还保存 `manifest.json`，含完整 resolved 配置（排除输出路径）、执行代码 commit 和样本数，因此 checkpoint、采样、scorer kwargs、分片边界、拓扑等配置变化会拒绝续接。Hugging Face Dataset fingerprint 在现有加载链中随进程变化，不能作为续传身份；模型权重/输入文件必须为不可变且顺序稳定的快照，不能在同一路径静默覆盖。不要向配置内放凭据。

单 writer 使用文件锁；每片先完整写入同目录 `.jsonl.tmp`，flush/fsync 后 `os.replace`。启动只认可最终 JSONL，校验行数、sample_id 顺序与必需字段后跳过；坏片、缺片、半片全部整片重算，已完成片不重写。任何音频、生成或 scoring 错误均 fail-fast，不发布失败片，不把失败样本计作成功。输出目标须为支持原子 rename 和文件锁的 POSIX 文件系统，完成后再另行同步 Blob；不直接向 `az://` 写分片。

## 测试与运行记录

```bash
uv run --python 3.12 --with pytest --with hydra-core --no-project \
  pytest -q plugins/phimm/tests/test_batch_infer_score.py
```

已运行 15 项轻量测试，覆盖配置组合、parquet 标量/列表路径与样本上限、UTF-8 与 evaluation 数值类型序列化、固定分片、尾片、空集、半片/坏片重算、manifest 冲突、写失败保留旧片、两片完成后重启、已完成片内容/mtime 不变，以及跨进程 Dataset fingerprint 改变但配置/样本数不变时仍可续传；主脚本 226 行，配置 36 行，测试 146 行。`pytest`、`ruff check`、`ruff format --check` 均通过。远端 Hydra 配置组合通过。

验收 checkpoint：V4A seed V2S3A，`az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/`。

验收使用已有 OpenASR English 配置 `data/val_data/openasr/openen_langhit_zip.yaml` 第一项 `ls_clean`（LibriSpeech test-clean，共 2,620 行），原始顺序前 64 行、4 片×16；路由已有 `val_openasr_en`，不加 Fisher override。当前 `main_asr_eval` 和工具共用 greedy、2 replica×TP1、`max_num_seqs=1`、concurrency=2；对照入口为 `python -m recipe.phimm.main_asr_eval --config-path /root/data/batch-infer-score-20261216 --config-name baseline_config`。

先找到正确 seed 历史目录 `az://orngwus2cresco/data/boren/outputs/v2611_eval/seed_s3v2_step15_openasr_20261209/val_data_gen/ls_clean/0.jsonl`：2620 条中包含本次全部 64 个 id，但同 raw 在当前 scorer 回放出现 2 条计数漂移，历史也缺当前 `word_kw`、`keyword` 返回项，故不用旧环境结果作为严格 A；在同一专用节点新跑当前 `main_asr_eval` 作 A，完整配置与输出保留在 `baseline_config.yaml`、`evaluation/ls_clean/0.jsonl`。

验收执行代码 snapshot 为 `27f9a0fdf4e5bd41782b7099fe8a493d0b568b60`。2026-12-15 19:10:03 PST 在恰好第 2 片发布后向 driver 发 `SIGKILL`，原目录直接续传；2026-12-15 19:12:17 PST 验收通过：已完成 2 片的 SHA256/mtime 不变，续传与不中断的 64 行完整字典逐条完全相同，raw、原样 ref、全部 8 项 scorer 返回值与当前 A 逐条精确相等，音频时长也逐条核对通过。分数项为 `score/wer/n_err/n_ref/nb_err/nb_ref/word_kw/keyword`；两侧均 55 errors / 4042 references，pooled WER **1.3607% → 1.3607%（收益 0.0%）**。证据为 `acceptance_summary.json`、`interruption-final.json`、`interrupted-final/`、`complete-final-fixed/`。

获授权恢复的 pool：`prod-westus2-cw-6/boren/seed-s3v2-openasr-n1-critical`，原用途 seed S3V2 OpenASR 评测，实际为单节点 8×H100 80GB；未使用或修改其他 Running 训练 pool。保留原 image `iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830`，运行环境 Python 3.12.9、torch 2.11.0+cu130、ray 2.54.0、vLLM 0.24.0，只做 `uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio` 注册代码，无 GPU 依赖替换。

LibriSpeech 验证通过后，在同 pool、同 seed 对 Fisher org 前 1,024 行做吞吐测试（16 片×64，8 replica×TP1、concurrency=64）：全部成功，各 rank 第二片 64 行耗时 23.48–26.98 秒，取最慢 rank 得到保守全池速率 `512/26.9835=18.9745` 条/秒。2026-12-15 19:16:20 PST 已在任务状态记录：按全量 266,555 行、25% 余量及 300 秒初始化，预计 **2026-12-16 00:14:02 PST** 完成；详细依据保存在 `throughput_summary.json`。

随后启动全量 Fisher org：同 seed、8 replica×TP1、concurrency=64、每片 256 行，仅运行参数增加 `+reward_map.fisher_org=val_openasr_en`，仓库配置未改。进程 `nice -n 10`，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`，音频处理/打分最多 2 个线程。2026-12-15 19:16:42 PST 开始，2026-12-15 23:02:00 PST 完成全部校验，早于保守 ETA；**266,555 条、1,042 片（最后一片 59 条）、失败 0**，逐行核对 sample_id 连续且无重复、分片行数及必需字段，全部通过。合计 **2,117,409 errors / 14,931,471 references，pooled WER 14.1808%**；Fisher 没有同量 baseline，收益不计算。

完整输出位于 `az://orngwus2cresco/data/boren/outputs/batch_infer_score/seed_v2s3a_20261216/fisher-full/`；父目录保留配置、运行日志、`fisher_summary.json`、`throughput_summary.json`、LibriSpeech 验收证据及当前 `main_asr_eval` 对照。原远端目录为 `/root/data/batch-infer-score-20261216/fisher-full/`，pause 后 Pod 已删除，应以 Blob 为准。归档成功后于 **2026-12-15 23:02:06 PST** 立即 pause 专用 pool，随后再次确认状态为 `Paused` 且 `PODS` 为空；未创建新 pool，未触碰其他训练 pool。

错误率比较写作 `A → B（收益 1 - B/A）`，A=0 时不计算相对收益；Fisher 全量没有同量的 A，只报告 pooled WER，不从小样本或其他数据集捏造相对收益。

## PR 前检查

rebase 无冲突；上游新增 random-split 模式和训练配置，未改变本次验收使用的 LibriSpeech/Fisher 配置、evaluation/scoring 或 rollout 接口。rebase 后重跑 15 项单测、Ruff 0.12.2 的 check/format 和 `git diff --check` 均通过；GPU 验收未重复，以上远端结果对应所记 snapshot。

针对改动文件运行完整 pre-commit hook 集，Ruff、mypy、配置生成、docstring、device/DataProto、命名及 compileall 均通过；全仓扫描的 `check-docs-time-info`、`check-license`、`validate-structure` 仍因已有文档日期、license 和测试目录问题失败，原始 base 快照也可复现，不在本 PR 中改无关文件。提交时仅跳过这三个已有失败的 hook；未宣称全仓 pre-commit 全绿。PR 等待主人逐行检查及独立 review，不自动合并或 approve。
