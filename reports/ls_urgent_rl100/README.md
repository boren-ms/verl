# 研究线：LS URGENT 100步RL

本目录只用于 `exp/ls-urgent-rl100`，不操作 EUR 资源或其他人的 pool。
训练沿用 v2d_eurs 的 lr、rollout、reward 和优化设置，按任务要求替换为 V2S3A seed、
单节点8 GPU、12,800条训练样本，以及0/50/100验证与50/100保存。
研究报告目录：`/home/boren/code/asr-exp-results/reports/2026-12/ls-urgent-rl100-20261217/`。

## CPU准备

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python hydra-core pyyaml blobfile pytest numpy regex jiwer whisper-normalizer kaldialign editdistance
nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m reports.ls_urgent_rl100.prepare --output /home/boren/code/asr-exp-results/reports/2026-12/ls-urgent-rl100-20261217/evidence
PYTHONPATH=plugins/phimm/src:. .venv/bin/python -m pytest -q reports/ls_urgent_rl100/test_prepare.py reports/ls_urgent_sim/test_eval_config.py plugins/phimm/tests/test_english_eval_scoring.py
```

`prepare.py` 核验训练manifest完整SHA256、12,800条唯一ID、ZIP64核验回执、LS clean/noisy
参考和ID严格配对、训练/LS测试无重叠，以及URGENT两份参考一致。
主人已选定小写manifest `train_100step_lowercase_ref_v1/data.jsonl`，完整SHA256为
`031ac6a7b8e16a59010ae74106a24c30087b856726b9e4660b14245bad797092`；配置和提交脚本双重断言。
音频及原始ZIP回执仍在 `train_100step`；CPU逐条核验小写派生仅改变四个批准字段，
原始manifest仍核验 `e3f1485716a2429bbea5e6c1f4fe40938cc3048ffa442c8c09f18f42ce4a9797`，不覆盖原数据。
OpenLong沿用原配方全部URI并枚举展开清单，每个语料读取第一份manifest；其余未逐份下载核SHA256。
CPU检查不等同于完整GPU dataset loader dry-run，不声称已重新解码seed@0。

## 开训门禁

`submit.py` 默认只dry-run；只有 `--execute` 才可能提交Ray作业。
必须提供外部 `training_pin.json`（`commit`、实际 `tn_path`、`tn_sha256`）和明确授权回执：

- `experiment_checks_approved=true`：五项实验检查已经得到确认。
- `canonical_tn_path_approved=true`：确认任务中的 `verl/utils/tn.py` 实际为
  `plugins/phimm/src/recipe/phimm/utils/tn.py`；不伪造不存在的路径。
- `pool` 和 `pool_assignment_reference`：明确分配的pool和分配通知证据；候选pool不算分配。
- `budget_gpu_hours=60`。
- `seed_alignment_relative_tolerance`：正数且不超过0.005。
- `minimum_trend_relative_gain`：预注册的最小效应，必须大于seed对齐容差。

脚本核验HEAD、TN SHA256、tracked代码无脏改动、manifest SHA256、W&B三个非秘密配置、
单节点8 GPU、Ray无running/pending作业、GPU无计算进程。
pool resume后重做editable install，并检查三个import路径均位于 `/root/code/verl`。
不注入 `DATA_PATH`、`USER_HOME_PATH`、`USER_DATA_PATH`、`USER_OUTPUT_PATH`。
不得把秘密写入授权回执或代码。

`LSUrgentTrainer` 只在标准ASRTrainerSync的seed验证计数返回时增加对齐检查，
初次优化之前要求LS两个clean WER与第1步历史seed相对差异不超过0.5%。
该门禁仍须在已分配GPU上实际运行后才算通过；CPU复算历史解码不替代新seed解码。

## 报告

`analyze.py` 只接受0/50/100三份完整 `.metrics.json`，输出两类独立表格：
同数据集seed到checkpoint的训练收益，以及每个checkpoint的clean到noisy差距。
均用 `1-B/A`，并检查最终 `WERR≥−10%`，不把缺失结果写成零。
clean退化也可能使噪声WERR变好，必须结合clean与OpenLong训练收益判读。

预算从明确接管pool并开始本任务用卡时计，验证与初始化均计入60 GPU h。
未获分配不得创建、申请、resume或占用pool；获分配后须用前台阻塞循环监控。
结果持久化且确认Ray无作业、GPU无进程后，才可暂停明确分配给本任务的pool。
