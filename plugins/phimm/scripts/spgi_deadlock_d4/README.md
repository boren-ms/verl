# D4 第一阶段：双臂 20 步成对 SFT-only

Last updated: 2027-01-02 PST（America/Los_Angeles）。实际 base：`dd81d497558ec72182c25a69818d432f811d68de`，分支 `exp/spgi-display-d4-paired-sft`。

本目录给 ExpManager 提供运行说明；CPU 数据入口为 `recipe.phimm.tools.spgi_d4`。本次只交付代码、配置和 CPU 测试，没有运行真实训练源 greedy、GPU 训练、远程写入或模型导出。24–32 GPU·h 是已批准的第一阶段预算，不是实耗；后续 RL 未获批准。本地不下载大 manifest 或模型权重。下列远程运行命令供后续经独立审阅的执行使用，不由本 PR 自动启动。

## P0：固定链路

| 项目 | 两臂共同固定值与核查结论 |
| --- | --- |
| 起点 | `az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/`，merged HF |
| LoRA | r320 / α640；`model.layers.*(gate_proj\|up_proj\|down_proj\|q_proj\|k_proj\|v_proj\|o_proj\|out_proj).*`，不含 `in_proj_qkv`；逐字匹配 `v2611_dev/opt_speed.yaml` 的最终覆盖，与历史 D_2400/A1/A2 对齐 |
| 优化 | `lr=6e-7`、constant、warmup 0、fresh optimizer，seed 42，20 steps，单个 epoch |
| 批次 | 1×8 GPU，global batch 128，micro batch 4，max_length / max_token_len_per_gpu 均 8192 |
| 数据 | `shuffle=false`、`mix=null`，一份预格式化 JSONL，完全保留 manifest 顺序；不设置 `add_task_info`、`post_process` |
| 存储 | `save_freq=20`，终点 `global_step_20`；独立 experiment_name 派生本地/远程目录；`resume_mode=disable` |
| 导出 | 通用 `convert_verl_to_pt.py --match-lora-merged --lora-alpha 640 --lora-rank 320`，省略 `--preserve-lora-precision`；随后通用 `convert_to_qwen_hf.py convert` |

`sft_base3a_2611r2.yaml` 默认 LR 确为 `6e-7` constant、warmup 0，但其默认 target regex 含 `in_proj_qkv`；本次薄配置显式纠正后者。A1/A2 为 RL、峰值 `1.6e-6`、warmup 20、200 步 cosine；不能把它的 LR 直接当作 20 步 token-level CE 的最优值。这里选择现有 SFT 默认量级（峰值比值 0.375，即低 62.5%），不给仅20步的预检再加 warmup 或 LR 搜索，以免新增因素和预算。r320 的有效更新幅度尚无本轮 GPU 实测；该选择是保守且可复现的预检起点，不声称已验证收敛或收益。若两臂均漂移或无可辨差异，先看 CE、格式和门评，再另提调参。

`V/sft/dataset.py` 的 `_load` 实际消费 `reward_model.gt_output`、`audio_path` 和音频读取字段；`_encode` 消费 `row[data.prompt_key]`（这里为 `prompt`）。`style` 本身不驱动重写。`create_audio_dataset` 只在 source 配置显式含 `add_task_info` 时调用该变换；本次 source 仅含 `dataset_name: jsonl` 与 `jsonl_paths: ${data.train_files}`，不再运行 `verl_format`。`extra_info` 被 SFT dataset 删除，`source`、`audio_id`、`duration`、`triggered` 保存在原 manifest 供审计。

`verl/trainer/sft_trainer_ray.py::_build_dataloader` 在单 driver 中固定 `dp_rank=0, dp_size=1`；`V/sft/trainer_ray.py` 调用基类后把 `train_sampler.shuffle` 改为 `data.shuffle` 并重建 loader。`DistributedSampler(shuffle=false, num_replicas=1)` 给出 `0..2559`，每128行连续成为一个 global batch；worker 的长度负载均衡可重排同批行，但不跨 global batch 改变样本集合。CPU 测试实际调用两层 `_build_dataloader`，检查完整20批和前两批逐行 token 顺序，不用手写 sampler 替代实码。

## P1a：远程 CPU 候选池

在已安装仓库插件的远程 CPU 节点执行，`PYTHONPATH` 包含 `plugins/phimm/src:plugins/qwen35_audio/src:.`。source 路径直接取当前六个 `config/data/train_data/offline_audio/split/{earnings_org,earnings_sc23,quartr_b2_1st74_org,quartr_b2_1st74_sc23,fisher_org,fisher_sc23}.yaml` 中的原始 JSONL，不读取 PR #89 的 clean 训练源。每源固定500条，共3000条，seed42。所有输入逐字节计算 SHA256，输出目录必须不存在；只写新的本地目录。

ExpManager 必须提供完整 eval 音频闭包的 manifest（可重复 `--eval-manifest`），至少覆盖 SPGI display/verb、Earnings21 verb、EN-US meetings/shiproom 以及正式护栏集。参数是原始或预格式化音频 JSONL，不是 YAML；必须包含 `audio_path` 和可用 ID。脚本同时排除 eval ID 与底层路径（忽略 `#` 分段范围，宁可过度排除）；统计记录全部 eval 输入路径及 SHA256。路径别名/复制件不能仅凭字符串检测，执行前需人工确认 denylist 覆盖和路径规范。

```bash
CUDA_VISIBLE_DEVICES='' python -m recipe.phimm.tools.spgi_d4 candidates \
  --eval-manifest /verified/eval-all-audio.jsonl \
  --count 3000 --max-duration 30 --seed 42 \
  --output-dir /root/data/d4-candidates
```

org/sc23 按原音频 ID 和底层文件做全局去重。SC23 多路径只接受完整内层 source 完全相同、外层百分比从0%到100%连续覆盖的分段，折回该共同内层 source；例如 `archive.audio!17:9599290#0.28:20.05#百分比` 保留为 `archive.audio!17:9599290#0.28:20.05`。同文件但内层秒级范围不同的分段明确拒绝；`canonical_paths()` 仅用于保守去重，不用于重建可播放路径，原路径列表仍留在 candidates 中。每条候选音频 duration 必须有限且 `0 < duration <=30`；未知时长、多文件拼接、损坏范围、空参考直接排除。等额轮转抽样避免 org 先抢完 sc23 配额；某源不足则报错，不降低配额或重复补样。

输出 `candidates.jsonl`、`tasks.parquet`、`statistics.json`、`SHA256SUMS`。3000条音频分别生成 display/verb 共6000个独立任务；prompt 直接调用 `V/data/prompts.py::get_task_prompt(style, "English", lang_hint=True)`。parquet 使用 `prompt`、标量 `audio_path`、`data_source=d4_display/d4_verb`、`reward_model.ground_truth` 与 `extra_info.id=<audio_id>:<style>`，没有 parent 字段，所以现有 batch tool 不会合并两个 style。reference 仅供现有 scorer 运行，绝不作为 SFT target。

≤30秒是候选的保守时长筛选，并不是已证明所有 greedy target 都满足8192 token；最终预算必须在 P1b 用真实 processor 和 SFT encoder逐条验证。3000条也不保证必有960条 cleaner 触发；不足时报错停止，由 ExpManager另提候选扩充，不能放宽 cleaner/guard 或改配额。

## 共享 greedy：只用既有 batch_infer_score

以下是 GPU 执行命令，当前未执行。需在获准的专用节点、干净且已提交的代码、兼容生产 vLLM 环境内运行；不要连接有训练任务的 Ray 集群。

```bash
OMP_NUM_THREADS=1 nice -n 10 python -u -m recipe.phimm.tools.batch_infer_score \
  actor_rollout_ref.model.path=az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400/global_step_2400/qwen_hf/ \
  actor_rollout_ref.model.lora_rank=0 \
  batch.parquet_files='[/root/data/d4-candidates/tasks.parquet]' \
  +reward_map.d4_display=val_openasr_en +reward_map.d4_verb=val_openasr_en \
  batch.output_dir=/root/data/d4-greedy \
  batch.shard_size=256 batch.concurrency=64 \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.seed=42 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1
```

批量入口原样复用现有 `ASRAgentLoop.generate_segments(validate=True)` 与生产 stop/no-repeat 配置，不新写模型推理。默认 validation_response_length=512，触及 length 的样本在 P1b 排除，不能把截断输出当监督。不要以改 decoding 参数换取配额而不记录新实验。输出位于 `manifest.json` 和 `generations/part-*.jsonl` / `part-*.complete.json`。P1b 按 `sample_id`、`source_id`、`data_source`、`audio_path` 四项绑定任务，使用 `raw` 而非 scorer 的 `cleaned`，并检查 shard 完成标记、摘要及原 batch input digest。只接受 merged D_2400、temperature0/top_p1/top_k−1/n1、匹配的seed、干净 commit 的 provenance；parquet 路径必须与候选目录原路径完全一致，禁止 limit/YAML transforms。batch tool 的 input_digest 不含 prompt，因此候选文件必须保持原位且不可变，另由候选 SHA256 和逐条任务重建校验 prompt 内容。

## P1b：远程 CPU 构造两臂

`--processor-path` 是已核实 D_2400 的本地 HF cache 目录，含原 tokenizer / processor / chat template；不需要载入模型权重。脚本仅加载 AutoTokenizer / AutoProcessor，并调用真实 `ASRSFTDataset._load/_encode`，因此音频展开、8192预算、chat prefix 和 assistant suffix 走训练同一路径，同时检查实际音频不超过30秒。CPU fixtures 验证功能契约；真实候选必须在这里重新通过真实 processor 检查。

```bash
CUDA_VISIBLE_DEVICES='' python -m recipe.phimm.tools.spgi_d4 paired \
  --candidates-dir /root/data/d4-candidates \
  --inference-dir /root/data/d4-greedy \
  --processor-path /verified/cache/D_2400/qwen_hf \
  --seed 42 --output-dir /root/data/d4-paired
```

两种 greedy 必须非空、有精确 English src/tgt/style 头、单段、正常 stop、无明显循环或超长，并全部通过真实 SFT encode。生产 `clean_v4` 纯函数来自 `asr-exp-results@847d513831f4b619e890a4f93e95d23886b70a62` 的 `clean_v4_generate.py` 与 `clean_v3.py` 最终生效 `KEEP_DOUBLE`；测试冻结纯函数 AST SHA256 和原8例，不依赖未合并 #89。仅正文触发，原 header 逐字保留；guard失败和非删词的表面重写不进入保底桶。`removed_words` 按原生产 word tokenizer 计数，必须 >0。

固定抽取960条 triggered +320条真正 unchanged 的 untriggered。每批48+16音频，随机但确定地排布64个相邻 display/verb 对，共20批、2560行。S0所有 target 为独立 greedy 原样；S1仅960条 triggered display target 改为 clean_v4。其余1600行以及全部 prompt/元数据逐字节一致。两臂 JSONL、统计、输入/输出 SHA256 和 processor asset SHA256 一起交付 ExpManager；脚本自身不上传，不覆盖远程数据。执行方必须校验 `SHA256SUMS` 后发布到新的、独立数据前缀，并在启动记录中保存实际 URI 与摘要。

## P2：薄配置与训练命令

以下命令仅供后续获准执行。`data.train_files` 可以是本地路径或已发布的 `az://` 路径，source 的 `jsonl_paths` 由该字段插值，不要只覆盖哨兵而让 source 仍指旧文件。

```bash
python plugins/phimm/submit.py --sft \
  --submission-id sft_d2400_spgi_deadlock_d4_s0_20 \
  --config-name sft_d2400_spgi_deadlock_d4_s0_20 \
  data.train_files=/root/data/d4-paired/s0.jsonl
python plugins/phimm/submit.py --sft \
  --submission-id sft_d2400_spgi_deadlock_d4_s1_20 \
  --config-name sft_d2400_spgi_deadlock_d4_s1_20 \
  data.train_files=/root/data/d4-paired/s1.jsonl
```

Hydra 完整 resolve 的单测归一化 experiment_name、派生输出目录和两个 manifest URI 后逐键严格相等。S1只继承S0并覆盖名称和 `data.train_files`；训练引擎源码改动为0行。运行前保存两臂完整 effective_config 与 manifest SHA，执行方不得临时单边改 LR、batch、seed 或 resume。

## 终点 CPU 导出：历史 BF16 路径

SFT checkpoint 在 `global_step_20/` 根目录保存 `model_world_size_8_rank_{0..7}.pt`，同级有 `optim_*`、`extra_state_*`、`data_0.pt`、`lora_train_meta.json`；不是 RL 的 `actor/`。通用 converter 的 `_resolve_actor_dir` 已支持根目录布局。执行方先核实 tracker、8个非空 model shards、lora meta (r320/α640)、step20、producer commit 和 effective_config，再运行以下命令。两臂均重复同一流程，分别给独立本地输出目录；可将 `--input` 指向对应的 `az://.../global_step_20`。

```bash
CUDA_VISIBLE_DEVICES='' python plugins/qwen35_audio/src/hf_qwen35_audio/convert_verl_to_pt.py \
  --input /verified/S0/global_step_20 \
  --output /root/data/d4-export-s0/lora_merged_model_states.pt \
  --local-cache /root/data/d4-export-s0/shards \
  --match-lora-merged --lora-alpha 640 --lora-rank 320 --workers 4
CUDA_VISIBLE_DEVICES='' python plugins/qwen35_audio/scripts/convert_to_qwen_hf.py convert \
  --src /root/data/d4-export-s0/lora_merged_model_states.pt \
  --template /verified/cache/D_2400/qwen_hf --config template \
  --out /root/data/d4-export-s0/qwen_hf --tag D4-S0 --step 20 --check-load
CUDA_VISIBLE_DEVICES='' python plugins/qwen35_audio/scripts/convert_to_qwen_hf.py verify \
  --src /root/data/d4-export-s0/lora_merged_model_states.pt \
  --out /root/data/d4-export-s0/qwen_hf
```

不使用 `V/sft/export_hf.py`：该包装器强制 `--preserve-lora-precision`，会保留FP32 adapter直到归并；这里通用 converter 默认先把 adapter 转 BF16，与历史 D_2400/C0/A1/A2 相同，然后按 α/r=2 归并。CPU 测试实际构造根目录 shard 并验证默认 adapter cast、归并与完整CLI输出；没有真实8-rank checkpoint或模型导出实测，不能据此宣称真实产物已验证。后续执行必须保存 converter commit、命令、合并 adapter pair数量、keys/shapes、check-load、verify 和产物SHA256；所有远程发布由 ExpManager按审批范围执行。

## CPU 验证与独立审阅

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=plugins/phimm/src:. \
  /tmp/d4-py312/bin/python -m pytest plugins/phimm/tests/test_spgi_d4.py \
  plugins/phimm/tests/test_sft.py plugins/phimm/tests/test_sft_checkpoint.py \
  plugins/phimm/tests/test_sft_runtime.py plugins/phimm/tests/test_sft_validation.py \
  plugins/phimm/tests/test_sft_full_eval_audit.py \
  plugins/phimm/tests/test_batch_infer_score.py \
  plugins/qwen35_audio/tests/test_convert_verl_to_pt.py -q --disable-warnings
```

2027-01-02 03:55 PST 本地验证：Python 3.12.13、torch 2.6.0+cpu、transformers 4.57.1、datasets 3.6.0；D4 定向38项通过，完整上述集合 **178 passed，575 warnings，75.75秒**。改动文件全部 pre-commit hooks 与 `git diff --check` 通过。现有 GitHub CPU CI 使用 torch 2.11 / transformers 5.3，不能用本地版本结果代替；本次尝试接入新增测试时，GitHub因OAuth缺少 workflow scope拒绝推送，因此撤回workflow改动，以上新增测试需手动运行，待有权限的人类提交者另行接入CI。

2027-01-02 04:09 PST 首轮独立审阅修复：P0-1 保留 Fisher SC23 完整内层秒级范围并拒绝不同内层 source；P2-1 在配额不足时提示增加 `candidates --count`、六源等额且为6的倍数、重新运行greedy，禁止放宽guard或重复补样。D4定向43项通过；上述完整CPU集合 **183 passed，575 warnings，76.17秒**，包括真实 `load_audio()` 对本地10秒WAV的2秒裁剪逐样本一致性回归；改动文件hooks与diff检查通过，待独立二轮复审。

独立 Codex reviewer 重点核对：原 cleaner AST/guard、org/sc23 与 eval 去重的身份假设、batch tool 单例分组与 raw schema、真实 processor预算过滤和配额不足停止、20批完整配对顺序、完整 Hydra resolve 单因素，以及通用导出省略 preserve flag 的历史精度契约。CPU 检查不能证明真实训练源触发覆盖、GPU 数值稳定性或识别收益。人类提交者仍须逐行理解改动并在目标环境运行相关测试后决定推进；本 Draft 未自审、未 merge。
