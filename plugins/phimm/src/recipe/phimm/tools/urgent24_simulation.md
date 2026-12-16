# URGENT24 经验分布模拟与 seed WER 对照

本工具不改变现有 `audio_augment`。以官方 **non-blind test** 的 `log/meta.tsv` 为唯一参数分布来源，不能使用 training YAML 代替。原始公开源码固定为 `urgent-challenge/urgent2024_challenge` commit `9f16cef8aed4effc948c22f53598648074ac1d63`，运行时检查 commit 与 tracked 文件干净状态，直接调用官方 `process_one_sample`，避免另写声学处理导致漂移。

## 准备与限制

- 运行全部模拟、测试和解码于独立远程节点；设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 并用 `nice -n 10`，默认串行模拟。
- 用 `uv` 在独立环境安装官方依赖 `numpy scipy librosa soundfile tqdm espnet resampy soxr`，记录实际版本；不要为模拟修改 GPU 评测环境的 baked 依赖。
- `noise.scp`、`rir.scp`、`speech.scp` 每行格式为 `uid sample_rate /absolute/path`；UID 必须有真实来源映射，缺素材直接失败，禁止用白噪声冒充。
- 发布的 `clean` 是 reference，可能已含 early RIR，不是原始 dry speech。严格重放必须给 `--speech-kind dry --speech-scp ... --rir-scp ...`。
- 只有 reference 时使用 `--speech-kind reference --reference-rir-policy substitute-late --rir-scp ...`；保留原参考已有的 early RIR，以替代 RIR 第一次超过峰值 0.1 倍为 onset，对齐后仅叠加 50 ms 以后的 late 部分，按 early energy 归一化，`--late-gain` 默认为 1。这是**替代 RIR 近似**，不是 bit-exact 重现；必须在 `--source-provenance` 记录替代来源，并单独检查 RIR 分组。`preserve` 仅用于不加 late 的诊断对照，不用作完整验收版本。
- reference 模式在 `(fs, rir_uid)` 内打乱完整参数元组；dry 模式在 `fs` 内打乱。二者均精确保留经验联合分布，输出采样率和每条长度不变。不同 seed 不保证每条参数都改变，singleton strata 无法改变。
- 不使用 codec、packet loss 或独立风噪，官方 test meta 没有这些退化项。

## 生成参数与模拟

以下命令在远程 `/root/code/verl` 内执行，`ROOT` 指本次独立实验目录。

```bash
python -m recipe.phimm.tools.urgent24_simulate plan \
  --meta "$ROOT/meta.tsv" --output "$ROOT/seed0_plan" --seed 0 --speech-kind reference
python -m recipe.phimm.tools.urgent24_simulate render \
  --meta "$ROOT/meta.tsv" --output "$ROOT/seed0" --seed 0 \
  --speech-kind reference --reference-rir-policy substitute-late --rir-scp "$ROOT/rir.scp" \
  --clean-manifest "$ROOT/clean_data_zip.jsonl" --clean-root "$ROOT/clean_audio" \
  --noise-scp "$ROOT/noise.scp" --official-checkout "$ROOT/upstream" \
  --source-provenance "$ROOT/source_provenance.json"
```

三个版本固定 seed `0,1,2`，另加 `--official-param` 生成逐条参数对照。不能挑 seed 隐藏失败版本。`--limit N` 只供小样本自测，先对完整 meta 采样后截取，不能把前 N 条当作整体分布。目录已存在时拒绝覆盖。

`meta.tsv` 记录每条的参数 donor，`audit.json` 记录源码身份、输入 meta SHA256、参数分布、模式限制、已完成条数和完成状态，`data.jsonl` 只在完整成功后生成。输出原采样率 PCM16 WAV，噪声裁剪 RNG 继续遵循官方 `fileid_N` 的 N。

## 解码与验收

配置 `config/v2611_dev/urgent/eval_urgent24_seed.yaml` 固定指定 V2S3A seed、LoRA=0、greedy、H0、单节点8卡。模拟版本用 Hydra override `data.val_data.0.jsonl_paths=<manifest>`，不要依赖 submit.py 未透传的环境变量；data_source 保持 `urgent2024` 以复用同一评分器，每次也解码 clean 下限。提交前保存 resolved Hydra config，核实最终 manifest、模型路径与 H0。

同一代码 commit、模型、前处理、解码配置下基准至少跑2次，逐条输出一致可停；否则需要3次。不要直接用历史9.03%。保留完整生成明细，每条必须有 `asr_detail.extra_info.id`、`n_err`、`n_ref`、`gts`、`output`。

```bash
python -m recipe.phimm.tools.urgent24_wer_report \
  --meta "$ROOT/meta.tsv" --baseline "$ROOT/A1/0.jsonl" --baseline "$ROOT/A2/0.jsonl" \
  --variant "seed0=$ROOT/seed0_eval/0.jsonl,$ROOT/seed0/meta.tsv,urgent2024" \
  --output "$ROOT/comparison.json"
```

每组独立计算 `A_mean`、跑间最大相对偏差 `n`、阈值 `max(2%, n)`；显示 `1-B/A_mean`，判定绝对偏差不超过阈值。各版本使用自身 meta 分组，禁止错用原始 meta 的退化标签。少于100条的组仅展示；A=0或无参考词则相对偏差未定义，不能默认为通过。计数按 `sum(n_err)/sum(n_ref)` 聚合，拒绝缺条、重复条、未知 ID、reference 改动。参数分布吻合不意味着 WER 自动达标，所有调参轮次须保留。
