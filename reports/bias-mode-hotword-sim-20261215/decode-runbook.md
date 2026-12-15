# 交给 ExpManager 的解码验证说明

## 1. 固定条件与代码隔离

本 worker 没有运行下列 GPU 命令。A 不重跑：EER v3 s1826 的冻结 H2 generated 基线为五集等权 22.6670、实体加权 8.5741；OpenLong v2d_eurs@1400 的冻结 E7 H2 三集等权基线为 8.4835。OpenLong 仅在 EER 实际解码有正收益后启动；离线理想上限不是实际正收益。

所有条件均为 `mode: bias`、`validation_source: generated`、`chain_size: -1`、`max_history: 1000`、`max_terms: 1000`，不是 text H2 加热词。H1000 大于两套数据的最大录音段数（EER 164、OpenLong 298）。三组使用相同 checkpoint、数据、sampling 配置和 prompt 任务模板，不另开训练。

| 条件 | 必须运行的代码 | EER 配置名 | OpenLong 配置名 |
| --- | --- | --- | --- |
| B1 原有 bias | `ccdb1b44609fdc5946a53444b46ad9b16b6fa96a` | `eval_eer_bias_b1_legacy` | `eval_openlong_bias_b1_legacy` |
| B2 R4 | 本分支实现提交，见 `implementation-report.md` | `eval_eer_bias_b2_r4` | `eval_openlong_bias_b2_r4` |
| B3 R6 | 同 B2 | `eval_eer_bias_b3_r6` | `eval_openlong_bias_b3_r6` |

配置目录为 `plugins/phimm/src/recipe/phimm/config/v2611_dev/eval/`。B2/B3 的配置继承 B1 的公共实验参数，不代表运行 legacy。B1 配置必须复制到独立的 `ccdb1b446` checkout 中运行；不要在新分支运行 B1 配置来冒充旧实现，因为新分支未指定 selector 时默认就是 r4。复制 B1 的两个新增 YAML 即可；原 `eval_enus_eer` / `eval_openlong_zip` 已存在于开发基线，不复制新 `context_prompt.py` 或 `agent_loop.py`。

模型地址：

- EER：`az://orngwus2cresco/data/boren/outputs/v2611/remax_2611s3a_org_sc23_v3/global_step_1826/hf_export`
- OpenLong：`az://orngwus2cresco/data/boren/outputs/v2611/longform_asr/v2d_eurs_step1400_hf`

## 2. B1 的长度风险：先决策，不静默改基线

2026-12-15 coordinator 已通知 ExpManager 的 EER B1 完成；这里保留长度风险说明供尚未启动的 OpenLong 使用，不要求重跑已完成的 EER B1。

基线 `generate_row` 在 HF processor 完整音频展开后检查 `rollout.prompt_length`，超限直接抛 `ValueError("Audio prompt has ... tokens; limit=...")`。它没有热词删除保护，不是截尾 prompt，也不是主动丢段；异常使相应 decode chain / 评估失败，不能把缺失录音当作完整结果。

这次统一配置 `data.max_prompt_length: 4096`，并由 rollout 继承；B2/B3 的硬保护另外取 `min(4096, rollout.prompt_length)`。B1 是否会报错及超限段数见新模拟表。若 B1 的完整 prompt 超过 4096，**当前 B1 配置应暂停 GPU 提交**，先让主人决定最小配置级办法：仅在旧代码上把 `data.max_prompt_length` 提高到不小于实测最大值的保守整数，并相应检查 `data.max_model_length = prompt + response`、vLLM 模型容量及显存。它不改变旧采选器，也不截断历史，但失去相同 4096 输入预算，报告必须注明。未经批准不要执行这一覆盖。若坚持三组同样 4096，只能另加删词适配或降低 cap，均已不再是这里定义的原始 B1，不应暗改。

## 3. R4/R6 运行时 bundle

两个实际节点的原生 Python 均缺 `wordfreq`，且 NLTK tagger / WordNet 缺失：训练节点 `remax-segcf-a1-n1-critical-0` 和评测节点 `long-history-n1-critical-0`，见 `image-preflight.json`、`evaluation-image-preflight.json`。不能声称镜像已预装。R4 需要 wordfreq/rapidfuzz；R6 另外使用 NLTK POS 和 WordNet。固定版本与冻结规则一致：`nltk==3.9.2 wordfreq==3.1.1 rapidfuzz==3.14.3`。

可直接使用已构建的 `/tmp/bias-r4r6-runtime-complete.tar.gz`，SHA256 为 `e01d31898d36d0898d203b208df9f3168a97d87d13c4cd3094414e85a982f33c`。本 workspace 所在机器和训练节点 `remax-segcf-a1-n1-critical-0` 均有该文件；训练节点已解包至 `/tmp/bias-r4r6-runtime/` 并通过严格版本、POS、WordNet 校验。原评测节点 `long-history-n1-critical-0` 也曾校验通过，但节点现已消失，新评测节点须重新分发并校验，不能依赖旧节点临时目录。不要使用缺少 wordfreq 的旧 `/tmp/bias-r4r6-runtime.tar.gz`。

分发后先核对 SHA256，再执行 `mkdir -p /tmp/bias-r4r6-runtime && tar -xzf /tmp/bias-r4r6-runtime-complete.tar.gz -C /tmp/bias-r4r6-runtime`。如需重建，在有网络的 CPU 构建环境中一次构建 bundle；不要让每个 decode worker 自动下载：

```bash
RUNTIME=/tmp/bias-r4r6-runtime
mkdir -p "$RUNTIME/deps" "$RUNTIME/nltk_data"
uv pip install --python /opt/conda/bin/python --target "$RUNTIME/deps" \
  nltk==3.9.2 wordfreq==3.1.1 rapidfuzz==3.14.3
PYTHONPATH="$RUNTIME/deps" uv run --no-project --python /opt/conda/bin/python \
  -m nltk.downloader -d "$RUNTIME/nltk_data" averaged_perceptron_tagger_eng wordnet
tar -czf /tmp/bias-r4r6-runtime-complete.tar.gz -C "$RUNTIME" deps nltk_data
sha256sum /tmp/bias-r4r6-runtime-complete.tar.gz
```

把 bundle 分发到每个 Ray 节点的同一绝对目录；也可打进评测镜像，不能只在 driver 的临时目录安装。设置：

```bash
export NLTK_DATA=/tmp/bias-r4r6-runtime/nltk_data
export PYTHONPATH="/tmp/bias-r4r6-runtime/deps:$REPO/plugins/phimm/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 \
  uv run --no-project --python /opt/conda/bin/python \
  "$REPO/reports/bias-mode-hotword-sim-20261215/dependency_preflight.py"
```

必须看到每个节点 `ready: true`、退出码0，固定版本、POS / WordNet、wordfreq实际查词、rapidfuzz实际距离运算均成功。新 B2/B3 配置已将 `NLTK_DATA` 和 `PYTHONPATH` 显式写入 `ray_kwargs.ray_init.runtime_env.env_vars`，避免外部 Ray head 的 worker 没继承 driver shell 环境；仍须在 Ray worker 端再检查一次路径和版本。bundle 的实际打包指纹和节点记录见主报告。无需修改 `pyproject.toml`，也未改变共享镜像或训练环境。

## 4. GPU 启动示例（仅供 ExpManager 执行）

先 `bls` 并按 ExpManager 的空闲 GPU / 镜像 preflight 和作业提交流程执行，不要抢正在训练的 GPU。以下只给 recipe 命令，Ray 集群启动和输出归档由 ExpManager 统一管理：

```bash
uv run --no-project --python /opt/conda/bin/python -m recipe.phimm.main_asr_eval \
  --config-name eval_eer_bias_b2_r4 \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  trainer.experiment_name=eval_eer_v3_s1826_bias_b2_r4_h1000_t1000
```

B3 替换成对应 `b3_r6` 配置名与独立实验名。B1 仅在旧代码 checkout 使用 `b1_legacy` 配置。OpenLong 通过 EER 门槛后再替换为 `eval_openlong_bias_*`。每次保存源码 commit、完整 resolved Hydra 配置、依赖版本、manifest SHA、125/440 录音与 3889/44692 段完整性、逐段 `previous_contexts`，B2/B3 额外保存 `asr_detail.asr_bias_terms_dropped`（含 max_terms 与 token 保护删除总数）。不要覆盖 A 或混入不完整失败输出。

EER 仍用 SpeechInsight 2.28.4 官方 nondisfluency/display 实体口径，检查 GetMetrics SHA256 为 `329cce87466c14b8d97a5bc05d665ebb36080601ac6057617b65aa260d3ad920`。OpenLong 新输出必须用冻结 E7 `bbd5f52d3` normalizer 重新计 D/S/I，不直接采用当前 recipe 在线 normalizer 的 WER；把三份新 jsonl 送回已有 CPU 分析环境，与 `/tmp/hotword-route-20261215/legacy_normalizer/` 及原对齐计数流程同口径复算。所有结果写 `EER/WER A → B（收益 100×(1−B/A)%）`，EER 同时给实体加权和五集等权，OpenLong 三集等权。

## 5. GPU 时预算（估计，不是本次测量）

最新 CPU 冻结模拟已完成：EER 125条/3889段、OpenLong 440条/44692段；完整结果见 `implementation-report.md`。H1000 足够覆盖全部历史（EER 最大164段，OpenLong 最大298段）。EER 的 B1/B2/B3 严格覆盖为59/54/73（分母161），B3 的4096保护触发1131段（29.08%）；OpenLong 为23435/9264/19702（分母24671），B2/B3保护触发25段（0.06%）/24608段（55.06%）。

**OpenLong B1 启动前必须解决预算决策**：冻结轨迹183段（0.41%）完整prompt超过4096，最高4224；旧代码会抛 `ValueError`，没有自动截断或丢段。只改配置的最小候选是把旧checkout的 `data.max_prompt_length` 提至4224，并核验 `data.max_model_length=4992`（4224+768）和vLLM容量；此方案未执行、未修改配置，须批准并单独标明B1预算与B2/B3不同。若必须严格同为4096，则需要另行授权B1删最旧词适配，不能声称仍是未改动基线；生成轨迹变化也可能出现新的超限。不能静默忽略失败录音后汇报完整集分数。

历史锚点：`../hotword-route-20261215/DESIGN.md`（bonnethead workspace）记录 OpenLong H2 三集在 8×H100 上 40.34 分钟，即 5.38 GPUh/条件。这里没有新的吞吐测量；全部历史长词表增加 prefill，R6 还增加 CPU 采选，不能简单按词表覆盖推算速度。

| 条件 | EER 五集预留 GPUh | OpenLong 三集预留 GPUh | 说明 |
| --- | --- | --- | --- |
| B1 | 0.8–2 | 7–10 | 若长度检查失败，先解决 B1 预算决策再提交 |
| B2 R4 | 0.8–2 | 6–9 | 稀疏词表；估计约历史 OpenLong 成本的 1.1–1.7 倍 |
| B3 R6 | 1–2.5 | 8–13 | prompt 接近 4096，CPU 词法与 token 保护开销较高 |
| 合计 | 2.6–6.5 | 21–32 | A 为 0；OpenLong 为条件性预算 |

使用 8 GPU 时 wall hours 约为 GPUh/8；多节点默认配置不是免费加速，若用 16 GPU 要按实际 wall time 重新记账。先拿 EER 首个条件实测初始化和稳态吞吐再修正；不要把本估计写成已花费 GPU 时。本 worker 本次 GPU 时为 0。
