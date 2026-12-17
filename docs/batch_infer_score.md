# 批量识别与 evaluation 打分

Last updated: 12/16/2026（西雅图 PST，UTC-8）

## 范围与入口

初始工具基于 `origin/boren/main_2611_dev` 的 `b95a1f169ce983c401932049bcf5459a6894d10c`，此前 rebase 至 `fdb17836a272da9b87459bf250eb0a4038eccbb2`；本轮统一本地/远程存储功能先执行 `git fetch origin`，从最新 `eb7e8174edbf2fab1cd4081d107bc65b24481476` 新建 `boren/batch-infer-remote-output` 分支。入口为 `recipe.phimm.tools.batch_infer_score`，配置为 `plugins/phimm/src/recipe/phimm/config/batch_infer_score.yaml`。不启动 trainer，不修改 rollout/scorer；一次执行依次完成识别、逐样本打分、分片发布。以下报告时间均为西雅图 PST（UTC-8），早期验收记录保留其实际执行 snapshot，不冒充本轮新运行。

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

- 数据 YAML 使用现有 `ASRDataset` 的加载、prompt transforms 和 validation groups：同 `(data_source, parent)` 的物理行按 `seg_start` 排序合并，与 evaluation 一样对完整 parent ref 整体打分。parquet 也复用同一个 `group_validation_rows` 和 `ASRDataset.__getitem__`，不自写分组规则；不支持 context-aware history。
- parquet 使用 `batch.parquet_files='[/path/input.parquet]'`，不得同时设置 `batch.dataset_yaml`。parquet 要求 verl-format 字段：`prompt`、`audio_path`、`reward_model.ground_truth`、`data_source`、可选 `extra_info`。
- 也可直接用 Hydra 的 `data.val_data` 指定现有配置内容。`batch.limit=64` 与 evaluation 的 `val_max_samples` 一样，在分组前取前 64 条物理行；默认 `-1` 全量。分组数据应提供包含完整 parent 的子集，避免上限截断最后一组；LibriSpeech/Fisher 每组一行不受此限制。
- 模型插件沿用 evaluation 的 `hf_qwen35_audio`；TP、生成长度、stop/no-repeat、`val_kwargs` 等用现有 `actor_rollout_ref` 覆盖。只支持 merged checkpoint、单次生成，不保存 token IDs。
- GPU 数必须整除 TP；内部 DP=PP=1，外部 replica 数为 GPU/TP，分片按 `shard_id % replicas` 分配。仅支持单节点，无额外 launcher。每个 replica 仅一个 semaphore，配额 `max(1, batch.concurrency // replicas)`；组内多段并发由原 `ASRAgentLoop.generate_segments` 管理，CPU 音频处理与打分线程上限为 2。
- 默认 greedy，seed 与 evaluation 一样由 rollout engine 配置，不额外覆盖逐样本 seed；小 adapter 仅转发 `generate(request_id, prompt_ids, sampling_params, audio_data)`，直接调用 `ASRAgentLoop.generate_segments(expand_segments(row), params, validate=True)`，无硬编码 sampling rate。`full_determinism=false` 沿用 evaluation：当前 vLLM 的 GDN_ATTN 明确不支持 batch-invariant 模式。续传一致性要求相同模型、硬件/软件、TP/replica 拓扑与配置；严格逐条验证使用 `rollout.max_num_seqs=1` 固定引擎调度，不承诺跨环境或任意并发 bitwise 一致。连接现成 Ray 集群加 `+ray_kwargs.ray_init.address=auto`，不得连接有训练任务的集群。

## 已归档运行配置

合入基线 `f8767a32496591cd87991d02548be5fc20cebe3c` 后，补交三次真实运行的 Hydra 配置到 `plugins/phimm/src/recipe/phimm/config/batch_infer_score/`；配置从 Blob 中的 `review-grouped-20261216/batch-ls.yaml`、`batch-earnings.yaml` 与 `fisher-full/manifest.json` 提取，而非重新猜测实验参数。以下命令在专用远程节点的仓库根目录执行；本次补配置只做本地 dry compose 与单测，未重新上 GPU 或跑数据。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python -u -m recipe.phimm.tools.batch_infer_score \
  --config-name=batch_infer_score/librispeech_test_clean64 \
  batch.output_dir=/root/data/batch-config-replay/ls-clean64

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python -u -m recipe.phimm.tools.batch_infer_score \
  --config-name=batch_infer_score/fisher_org_full \
  batch.output_dir=/root/data/batch-config-replay/fisher-full

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python -u -m recipe.phimm.tools.batch_infer_score \
  --config-name=batch_infer_score/earnings22_u2_parent \
  batch.output_dir=/root/data/batch-config-replay/earnings22-parent
```

- `librispeech_test_clean64.yaml`：test-clean 的 `ls_clean` 前 64 个物理行，4 片×16，2 replica×TP1、concurrency=2、`max_num_seqs=1`，使用 V2S3A seed、greedy、seed=0；`ls_clean` 沿用 evaluation 的 `val_openasr_en` 路由。
- `fisher_org_full.yaml`：原 Fisher YAML、全量 `limit=-1`、每片 256、8 replica×TP1、concurrency=64、`max_num_seqs=32`，包含真实运行的唯一 reward override `reward_map.fisher_org=val_openasr_en`。
- `earnings22_u2_parent.yaml`：继承相同 seed/checkpoint 与严格验收生成设置，读取归档的完整 `earnings22-parent.jsonl`（208 行、1 parent），不是对原数据简单截前 208 行；可用 `BATCH_EARNINGS22_PARENT_JSONL=/本地/同一文件.jsonl` 改为节点上的已下载副本。保留 `max_prompt_length=2048`，以及当时从 resolved 配置派生后固定的 `max_model_length=1792`、`max_num_batched_tokens=1792` 和 rollout/teacher `prompt_length=1024`，不重新插值；禁用 context history，按原 evaluation 的 `earnings22_u2=val_openasr_en` 打分。
- YAML 保留原输出目录、对照 evaluation 的临时目录及 trace/train_data 元信息，机器相关处有注释；本工具仅消费 `val_data`。复跑须像示例覆盖为新的空输出目录，因为新 commit 的 manifest 不能续接旧 commit 的片。已有 Ray 地址用 `auto`，替代原 Fisher 节点 IP `10.153.110.22:6380`；只连接专用集群，也可覆盖 `ray_kwargs.ray_init.address`，模型/checkpoint、输出目录和资源设置均可正常 Hydra override。
- 轻量检查：`uv run --python 3.12 --with pytest --with hydra-core --no-project pytest -q plugins/phimm/tests/test_batch_infer_score.py`，含三份配置的完整 Hydra compose/插值解析与关键运行参数断言，不下载模型或音频。

本次配置归档检查（2026-12-16 PST）：27 项单测通过，Ruff 0.12.2 的 check/format 和 `git diff --check` 通过；另将三份配置 resolve 后与实际运行归档完整比对，仅 earnings 子集本地路径改为同文件 Blob 归档、Fisher Ray 地址改为 `auto`，以及继承的 HOME 临时目录随机器变化。pre-commit 除已有全仓 `check-docs-time-info`（5 篇旧文档缺日期）、`check-license`（已有 Python 文件缺 license）和 `validate-structure`（已有 tests 目录布局）外通过，不修改无关文件，也不将本次轻量检查写成重新跑数。

## 输出与续传

### 可选参考响应打分（2026-12-17 PST）

`batch.score_reference=true` 仅支持单段行，默认关闭，不修改 greedy 解码或原有 `scores`。
工具保留 greedy 响应正文前的语言头和格式行原文，后接原样 ground truth，保存为
`reference_raw`；不补写或纠正语言/格式标签。非标准头的原因记在
`reference_header_issues`（语言头缺失、与样本 language 不符、不是独立的
`<VERBATIM>\n` 行），分析时可单独剔除。该标记是格式审计，训练 reward 的
语言/格式分项仍由原 scorer 判断。

参考响应仍通过 `score_response` 和原 `reward_map` 打分，传入同条 greedy 的
measure 字典作为 `extra_info.greedy_reward`，与 sampled training 的条件评分语义一致。
新增 `reference_scores` 和 `reference_advantage = reference_scores.score - scores.score`。
对于 `asr_vote`，原 greedy 调用没有 baseline，`scores.score=0` 是 baseline 收集角色的
实际返回值；参考调用有 baseline，计算 delta/absolute votes。应分别报告两次实际返回值，
不能把该训练角色差值简化成两个独立的无 baseline 调用（后者都会返回零），也不能
把它默认等同于 WER。保留各 measure、vote、clip、语言/格式项以便审计。

此选项不实现参考注入、LUFFY、训练或 context-aware batch 生成。

每片为 `part-000000.jsonl`，每行包含：`sample_id`（从 0 开始的稳定 validation group 序号）、`source_id`、`data_source`、`audio_path`、实测 `audio_duration`（秒）、原样 `ref`、`raw`、`cleaned`、`scores`。单音频 raw 为字符串，原音频列表或多行合并组的 raw 为有序字符串列表，audio_path 同步保存全部分段路径；cleaned 是 `get_hyp_text` 去语言头/TXT 等标记后的合并文本，**不是 normalizer 后文本**。

打分直接调用 `score_response(config, row, texts, extra_info=...)`：与 `main_asr_eval` 一样保留 raw 分段给 scorer，scorer 内部执行自己的去标记和 normalization，避免提前抹掉语言/格式信息导致 reward 改义；cleaned 保存对应的去标记视图。逐样本按原 `data_source`、`reward_map`、`rewards` 及 kwargs 路由，保存返回的全部分项；无额外 scorer 或自写映射表。

输出目录还保存 `manifest.json`，含完整 resolved 配置（排除输出路径）、脚本所在 Git 仓库的 commit、`dirty=false`、group 样本数及全部输入物理行 `(data_source, audio_path, ground_truth)` 连同分组顺序的 SHA256。因此数据内容、checkpoint、采样、scorer kwargs、分片边界、拓扑等变化会拒绝续接；脚本通过 `git -C <脚本目录>` 定位仓库，工作树有已跟踪修改或非忽略的 untracked 文件则拒绝运行，不受调用者 CWD 影响。Hugging Face Dataset fingerprint 在现有加载链中随进程变化，不能作为续传身份；同路径模型权重仍须是不可变快照。不要向配置内放凭据。

Ray 环境设置抽为 `utils.env.prepare_ray_env`，`main_asr_remax` 和本工具共用原逻辑，保留 `DATA_PATH/USER_HOME_PATH/USER_DATA_PATH/USER_OUTPUT_PATH` 的显式环境覆盖及 cudart 路径设置；trainer、rollout、scorer 和 agent_loop 均未修改。

本地与远程统一使用 `OutputStore` 和同一种目录结构：根目录保存 `manifest.json`，分片及完成标记分别为 `generations/part-000000.jsonl`、`generations/part-000000.complete.json`。两种路径都先在本地临时目录写完分片并校验，再发布 JSONL，最后发布完成标记；续传都要求标记与 JSONL 同时存在，回读并校验行数、sample_id 顺序、必需字段和 SHA256 后才跳过。坏片、缺片、缺标记和半片均整片重算，已完成片不重写。任何音频、生成或 scoring 错误均 fail-fast，不把失败样本计作成功。

**兼容性变化（2026-12-16 PST）**：旧版根目录下的 `part-*.jsonl`（例如既有 `fisher-full/`）仍可按原格式读取，内容未修改；新版不直接续传这些旧布局，发现根目录旧片会明确拒绝，且旧 commit 的 manifest 本身也不匹配。新运行请使用新目录，不要编辑旧 manifest 或仅补写标记伪装身份。新版生成的本地目录完整拷到 Blob 或拷回本地后，只要 clean commit、配置与数据相同，覆盖 `batch.output_dir` 即可直接续传。生成和评分语义不变，改变的是发布布局与完成条件。

### 直接输出 Azure Blob

`batch.output_dir` 支持 POSIX 路径和 `az://account/container/prefix/`。只有底层 IO 不同：本地使用 flush/fsync 与 `os.replace` 原子发布（临时目录建在输出文件系统内）；Azure 复用 checkpoint 和 validation 的 `verl.utils.azure_io.upload_path` 以及已有 `blobfile` 同步上传，不新增依赖，也不依赖 Blob rename。两种路径的完成标记均包含样本边界、行数和 SHA256，覆盖前移除旧标记，成功后清理该片临时文件。正常退出清理临时目录，SIGKILL 可能残留临时文件但不影响续传。

启动先列出目录，读取并比对 `manifest.json`；不一致或已有片却没有 manifest 均拒绝续传。续传仅对同时存在 JSONL 和完成标记的候选片回读，校验内容及标记后跳过；已完成片及标记不重写。Blob 的上传/认证/网络错误直接传播，不当作已完成；首次 manifest 上传若中断导致 JSON 损坏会安全拒绝启动，应换用新目录，不自动接受未知身份的数据。

同一远程目录必须保持**单 writer**。本地按远程 URI 哈希加锁只防止同一节点的重复进程，不是跨节点 Blob lease；不要从多个节点并发写同一目录。不同任务使用不同 prefix。

```bash
OMP_NUM_THREADS=1 nice -n 10 python -m recipe.phimm.tools.batch_infer_score \
  --config-name batch_infer_score/librispeech_test_clean64 \
  batch.output_dir=az://orngwus2cresco/data/boren/outputs/batch_infer_score/remote-test-20261216/
```

在同一 clean commit、相同配置和数据下重跑此命令即可续传。改变输出目录不改变 manifest 身份，改变代码 commit 或其他已记录配置则需要新的 prefix。消费者只能读取带有效完成标记的片，不能把单独出现的最终 JSONL 视为已完成。

## 测试与运行记录

```bash
uv run --python 3.12 --with pytest --with hydra-core --no-project \
  pytest -q plugins/phimm/tests/test_batch_infer_score.py
```

review 修复后已运行 24 项轻量测试，覆盖配置组合、parquet 标量/列表路径与样本上限、UTF-8 与 evaluation 数值类型序列化、固定分片、尾片、空集、半片/坏片重算、manifest 冲突、写失败保留旧片、两片完成后重启、跨进程 Dataset fingerprint 不影响续传，并新增原生分组/排序/完整 ref、raw texts 与 n_segments 传给 scorer、多 replica 待处理片恰好一次、异常片不发布、脚本 Git 定位/dirty 拒绝、内容哈希和共享 Ray 路径覆盖测试；主脚本 248 行，配置 36 行，测试 350 行。`pytest`、`ruff check`、`ruff format --check` 均通过。

验收 checkpoint：V4A seed V2S3A，`az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/`。

验收使用已有 OpenASR English 配置 `data/val_data/openasr/openen_langhit_zip.yaml` 第一项 `ls_clean`（LibriSpeech test-clean，共 2,620 行），原始顺序前 64 行、4 片×16；路由已有 `val_openasr_en`，不加 Fisher override。当前 `main_asr_eval` 和工具共用 greedy、2 replica×TP1、`max_num_seqs=1`、concurrency=2；对照入口为 `python -m recipe.phimm.main_asr_eval --config-path /root/data/batch-infer-score-20261216 --config-name baseline_config`。

先找到正确 seed 历史目录 `az://orngwus2cresco/data/boren/outputs/v2611_eval/seed_s3v2_step15_openasr_20261209/val_data_gen/ls_clean/0.jsonl`：2620 条中包含本次全部 64 个 id，但同 raw 在当前 scorer 回放出现 2 条计数漂移，历史也缺当前 `word_kw`、`keyword` 返回项，故不用旧环境结果作为严格 A；在同一专用节点新跑当前 `main_asr_eval` 作 A，完整配置与输出保留在 `baseline_config.yaml`、`evaluation/ls_clean/0.jsonl`。

验收执行代码 snapshot 为 `27f9a0fdf4e5bd41782b7099fe8a493d0b568b60`。2026-12-15 19:10:03 PST 在恰好第 2 片发布后向 driver 发 `SIGKILL`，原目录直接续传；2026-12-15 19:12:17 PST 验收通过：已完成 2 片的 SHA256/mtime 不变，续传与不中断的 64 行完整字典逐条完全相同，raw、原样 ref、全部 8 项 scorer 返回值与当前 A 逐条精确相等，音频时长也逐条核对通过。分数项为 `score/wer/n_err/n_ref/nb_err/nb_ref/word_kw/keyword`；两侧均 55 errors / 4042 references，pooled WER **1.3607% → 1.3607%（收益 0.0%）**。证据为 `acceptance_summary.json`、`interruption-final.json`、`interrupted-final/`、`complete-final-fixed/`。

获授权恢复的 pool：`prod-westus2-cw-6/boren/seed-s3v2-openasr-n1-critical`，原用途 seed S3V2 OpenASR 评测，实际为单节点 8×H100 80GB；未使用或修改其他 Running 训练 pool。保留原 image `iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830`，运行环境 Python 3.12.9、torch 2.11.0+cu130、ray 2.54.0、vLLM 0.24.0，只做 `uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio` 注册代码，无 GPU 依赖替换。

LibriSpeech 验证通过后，在同 pool、同 seed 对 Fisher org 前 1,024 行做吞吐测试（16 片×64，8 replica×TP1、concurrency=64）：全部成功，各 rank 第二片 64 行耗时 23.48–26.98 秒，取最慢 rank 得到保守全池速率 `512/26.9835=18.9745` 条/秒。2026-12-15 19:16:20 PST 已在任务状态记录：按全量 266,555 行、25% 余量及 300 秒初始化，预计 **2026-12-16 00:14:02 PST** 完成；详细依据保存在 `throughput_summary.json`。

随后启动全量 Fisher org：同 seed、8 replica×TP1、concurrency=64、每片 256 行，仅运行参数增加 `+reward_map.fisher_org=val_openasr_en`，仓库配置未改。进程 `nice -n 10`，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`，音频处理/打分最多 2 个线程。2026-12-15 19:16:42 PST 开始，2026-12-15 23:02:00 PST 完成全部校验，早于保守 ETA；**266,555 条、1,042 片（最后一片 59 条）、失败 0**，逐行核对 sample_id 连续且无重复、分片行数及必需字段，全部通过。合计 **2,117,409 errors / 14,931,471 references，pooled WER 14.1808%**；Fisher 没有同量 baseline，收益不计算。

完整输出位于 `az://orngwus2cresco/data/boren/outputs/batch_infer_score/seed_v2s3a_20261216/fisher-full/`；父目录保留配置、运行日志、`fisher_summary.json`、`throughput_summary.json`、LibriSpeech 验收证据及当前 `main_asr_eval` 对照。原远端目录为 `/root/data/batch-infer-score-20261216/fisher-full/`，pause 后 Pod 已删除，应以 Blob 为准。归档成功后于 **2026-12-15 23:02:06 PST** 立即 pause 专用 pool，随后再次确认状态为 `Paused` 且 `PODS` 为空；未创建新 pool，未触碰其他训练 pool。

错误率比较写作 `A → B（收益 1 - B/A）`，A=0 时不计算相对收益；Fisher 全量没有同量的 A，只报告 pooled WER，不从小样本或其他数据集捏造相对收益。

## Review 修复与重新验收

独立 review 指出第一版逐物理行生成/打分会偏离 evaluation 的 parent 分组口径。本次修复执行 snapshot 为 `48a22bc0f3680a5030454cc74d1b5d4572a2a2ef`：YAML 与 parquet 都复用原 validation grouping，并通过 `ServerAdapter` 直接调用原 `ASRAgentLoop.generate_segments`，不改 agent_loop、rollout 或 scorer；main_asr_remax 与本工具共享 `prepare_ray_env`，保留四个路径环境变量的显式覆盖。另补输入内容 SHA256、脚本目录定位 Git/dirty 拒绝、per-replica semaphore、带 index/audio_path 的错误信息及相关单测。

LibriSpeech test-clean 前 64 行在修复后的生成路径上重新验收：4 片×16，greedy、2 replica×TP1、concurrency=2、`max_num_seqs=1`。2026-12-15 23:50:25 PST 恰好发布 2 片后对 driver 发 `SIGKILL`（returncode=-9）；续传后 64 行完整字典与不中断运行一致，原两片 SHA256/mtime 不变。再次运行当前 `main_asr_eval` 对照 A，raw、原样 ref、全部 8 项分数逐条精确一致，两侧均 **55 errors / 4,042 references，WER 1.3607% → 1.3607%（收益 0.0%）**；新证据为 `interruption.json`、`comparison-ls.json`、`complete-ls/`、`interrupted-ls/` 和 `evaluation-ls/`。

Fisher 全量分组审计使用原配置和原 `ASRDataset`：**266,555 个物理行 = 266,555 个组，group size 分布 `{1: 266555}`，全部 singleton**，因此第一版已发布的全量 Fisher 结果不受这次 grouping bug 影响。本次未重跑 Fisher 全量，也不声称旧全量结果是新生成路径重新验证所得；审计证据为 `fisher-group-audit.json`。

带多行分组的验收选择现有 `openlong_all_2parents_error_2609r2b_u2.yaml` 中 `earnings22_u2` 的第一个完整 parent：`az://orngwus2cresco/data/boren/data/openasr_long_jsonl/earnings22/test-00007-of-00028/audio/4.wav`，208 个物理行合成 1 个样本。两侧使用现有 `eval_u2_context.yaml` 的 reward_map（`earnings22_u2=val_openasr_en`）、`max_audio_dur=null`、`max_prompt_length=2048`，共用 `asr.context_aware.enable=false`、`asr.context_aware.validation_source=null` 作 independent control，不启用历史上下文，不新增 scorer，不截断 parent；保留子集与选择记录便于复核。

2026-12-16 00:21:41 PST 多段分组验收通过：新工具输出为 1 行、`raw` 为 208 段列表，与当前 `main_asr_eval` 的 raw、原样 ref、全部 8 项分数逐条精确一致；两侧均 **855 errors / 14,735 references，pooled WER 5.8025% → 5.8025%（收益 0.0%）**。证据为 `comparison-earnings.json`、`earnings-selection.json`、`earnings22-parent.jsonl`、`complete-earnings/` 和 `evaluation-earnings/`，统一摘要为 `review-acceptance-summary.json`。

本轮于 2026-12-15 23:35:20 PST 再次恢复同一个原 paused 的 `seed-s3v2-openasr-n1-critical` pool，保持其原用途和 image，未触碰 Running 训练 pool。全部配置、子集、日志、JSONL、分组审计及对照摘要归档至 `az://orngwus2cresco/data/boren/outputs/batch_infer_score/seed_v2s3a_20261216/review-grouped-20261216/`，回读摘要与原文件逐字节一致（SHA256 `7c5fa405b3a35e88f3fa0fd7e0fa03636b70a22c1440a73466ba2ec7b974f91a`）；归档后于 **2026-12-16 00:23:02 PST** 立即 pause 回去，并确认 `Paused` 且 `PODS` 为空。

## PR 前检查

rebase 无冲突；上游新增 random-split 模式和训练配置，未改变首次验收使用的 LibriSpeech/Fisher 配置、evaluation/scoring 或 rollout 接口。首次 rebase 后 15 项单测通过；review 修复后扩展至 24 项单测，Ruff 0.12.2 的 check/format 和 `git diff --check` 均通过。第一版远端结果对应所记 snapshot，生成路径改为同源复用后的重新验收另列于下节。

针对改动文件运行完整 pre-commit hook 集，Ruff、mypy、配置生成、docstring、device/DataProto、命名及 compileall 均通过；全仓扫描的 `check-docs-time-info`、`check-license`、`validate-structure` 仍因已有文档日期、license 和测试目录问题失败，原始 base 快照也可复现，不在本 PR 中改无关文件。提交时仅跳过这三个已有失败的 hook；未宣称全仓 pre-commit 全绿。PR 等待主人逐行检查及独立 review，不自动合并或 approve。

## 统一本地与 Blob 输出验收（2026-12-16 PST）

本轮基于 `eb7e8174edbf2fab1cd4081d107bc65b24481476`，实际远端执行 clean commit 为 `87723e101d17c6801493295b4cb46e55764607b2`；后续只追加验收文档，不把新文档 commit 伪称为已运行 snapshot。全部使用归档配置 `batch_infer_score/librispeech_test_clean64`，不改模型、数据、采样或 scorer。首次远端预检发现 `blobfile.glob` 返回 iterator，已修复空 iterator 的真假判断，并让 fake 同样返回 iterator；该失败尝试没有发布任何分片，正式验收改用全新 prefix。

2026-12-16 10:38 PST 先执行 `bls`：现有 Running 节点均有训练用途，未占用它们；10:41:11 PST 恢复已授权的 `seed-s3v2-openasr-n1-critical`，cluster/namespace 为 `prod-westus2-cw-6/boren`。Pod UID 为 `2583654b-cb1f-40df-83bb-6662b4574b35`，物理节点 `dh115-r145-node-02`，保留原 image `iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830`，实际 imageID 相同、restart count 为 0。8 张 H100 初始均空闲，Ray 实际公布 8 GPU；仅本次推理使用 2 replica × TP1。通过 `bpush` 同步并核验 commit，使用现有 Python 3.12.9 环境 `uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio` 注册代码，没有替换镜像或运行时依赖；CPU 编排及传输均加 `nice`，driver 另设 `OMP_NUM_THREADS=1`。

正式输出直接写入 `az://orngwus2cresco/data/boren/outputs/batch_infer_score/remote-test-20261216-r2/`。10:58:58 PST 启动，11:03:41 PST 在 `part-000001` 的 JSONL 和完成标记均发布后对 driver 发 `SIGKILL`，returncode 为 -9；此时完成 **1/4 片**。同命令续传报告 `pending_shards=3`，仅补余下 3 片；原已完成片及标记的 SHA256、Blob mtime 均不变，最后 4 片 × 16 行全部通过完成校验。

与上轮原本地输出的 Blob 归档 `seed_v2s3a_20261216/review-grouped-20261216/complete-ls/` 比较：**64 行完整字典逐条一致**，包括 raw、原样 ref、cleaned、音频路径/时长及全部 8 项 scores，不仅是 WER 相同。两侧均为 **55 errors / 4,042 references，WER 1.3607% → 1.3607%（收益 1 - B/A = 0.0%）**。本次没有重跑 Fisher，也没有把旧 `fisher-full/` 转换或覆盖。

追加三次真实续传检查：原远程目录重复运行、完整拷回 POSIX 目录后运行、再完整拷到 `remote-test-20261216-r2-roundtrip/` 后运行，均报告 `pending_shards=0`，不启动 GPU 推理。往返不改 manifest、分片或标记的内容，证明两种后端共用布局和完成判断。

11:07:35 PST 全部验收通过并写好证据，11:07:57 PST 立即 pause 原专用 pool，随后确认状态为 `Paused` 且 Pod 已删除；没有操作其他训练 pool。正式目录的 `evidence/` 保存 `acceptance.json`、强杀/续传/重复运行/本地往返日志、`acceptance_driver.py` 和 `node-identity.txt`，其中 JSON 记录时间、实际 commit、kill 返回码、已完成片 SHA256/mtime、逐条比较及 WER；不需要依赖已 pause 节点的临时磁盘复核结果。

最终轻量单测 **49 passed**，同接口参数化覆盖本地与 fake Azure 的中断上传、完成标记缺失/损坏、数据 SHA256/行数损坏、缺 payload、只补未完成片、manifest 冲突、旧布局只读拒绝，以及本地/远程目录往返和 CLI 入口续传；Ruff 0.12.2 的 check/format 与 `git diff --check` 通过。pre-commit 其余 hook 通过；上述三个全仓失败在 `eb7e8174e` 的独立快照中复现，不在本轮修改。PR 为 `https://github.com/boren-ms/verl/pull/13`，base 为 `boren/main_2611_dev`，保留 draft 等待人类逐行审核及亲自测试，不自动 merge 或 approve。

### CPU-only reference rescoring

Set `batch.reference_only_from` to an existing completed output prefix to read
its saved greedy responses and run reference scoring through the same training
`reward_map`, without initializing Ray or a model. It defaults to `null`.
Use a different `batch.output_dir`; the original dataset, effective non-batch
configuration and shard size must match. Source shards are checked against
their completion hashes. The output manifest records the source commit and
manifest hash. Existing greedy scores and raw responses remain unchanged.

`batch.reference_only_nonstandard=true` only re-scores responses previously
flagged with abnormal headers and copies the other rows. It defaults to false.
The mode republishes a complete dataset so sample IDs and shard resume semantics
remain unchanged. Use low CPU concurrency (for example 2), `CUDA_VISIBLE_DEVICES=''`
and `nice` on a remote node. All leading language/style header lines, including
repeated language headers, are preserved verbatim before appending the original
reference. Repeated headers remain flagged and are not repaired.
