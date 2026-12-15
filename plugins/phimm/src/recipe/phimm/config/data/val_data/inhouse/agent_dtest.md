# Agent DTEST 正式评测

Last updated: 12/15/2026

## 数据与口径

- 已发布数据：`az://orngwus2cresco/data/boren/data/Evaluation/agent_dtest_20261213_v1/`。
- 8 个集：en-US、fr-FR、de-DE、es-ES、es-MX、it-IT、ja-JP、pt-BR；共 12,170 条。
- `text` 保留原始 `DisplayTranscription`，包括 `<disfluency>` 标签；`entity_transcription` 保留原始 `Transcription`，但本评测不计算 EER。
- `agent_dtest.yaml` 使用 Display + 语种提示；`agent_dtest_moe.yaml` 使用固定提示词 `Transcribe the audio clip into text.<audio>`，与旧 MoE 对照协议一致。
- 解码沿用 `eval_base`：greedy、rollout seed 0、最多 512 个输出 token、音频上限 30 秒、无历史上下文。
- 原生打分复用 `recipe/phimm/reward/asr_inhouse_measure.py:eval_score`，由 `getdfmetrics` TER 2.22.1 的 `disfluencytolerant` 后端计算，按 locale 分别注册，`compute_eer=false`。
- 每集 DT-TER = `sum(dter_n_err) / sum(dter_n_ref)`；Agent average = 8 个集的 DT-TER 等权平均，不是按 token 或样本数加权。
- `v2611_dev/base.yaml` 注册 `reward_map` 和 `asr.validation_baseline.suites.agent`；只有 8 集齐全才产生 `val-core/agent/dter_p_err/mean@1`。训练日志为比例，报告中乘 100 展示百分比。
- MoE seed 参考依次为 12.05、13.64、13.40、11.11、8.99、12.73、11.34、13.72%，均值 12.1225%（12.12%）。这些只是对照基线，不替代实际解码结果。

## 正式入口

在已同步代码、已启动 Ray 的独占 1×8 节点上运行；模型必须是合并后的 HF checkpoint。

```bash
python plugins/phimm/submit.py --submission-id agent-dtest-seed-UNIQUE \
  --evaluate --config-name eval_agent_dtest_hint \
  actor_rollout_ref.model.path=az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/ \
  trainer.experiment_name=agent_dtest_seed_UNIQUE
```

MoE 固定提示对照改为 `--config-name eval_agent_dtest_moe`。无需自定义 `--config-path`、绝对 Hydra searchpath 或临时目录。

## 数据准备与独立复算

准备脚本只做字段映射，不重新规范化参考；原始 manifest 按字节保存在 cache 中，记录 SHA256、txflow_id 和 WAV 头统计。默认不发布；`--publish` 仅允许不存在或内容完全相同的 Blob，并做回读校验，数据错误会阻止发布。

```bash
python plugins/phimm/scripts/agent_dtest/prepare.py --cache-dir /root/data/agent_dtest_cache
python plugins/phimm/scripts/agent_dtest/score.py \
  --generations /root/checkpoints/v2611_eval/agent_dtest_seed_UNIQUE/val_data_gen \
  --output-dir /root/checkpoints/agent_dtest_audit/seed_UNIQUE --variant hint
```

`score.py` 默认从已发布 catalog 和 manifests 校验每集 UUID 恰好一次、参考未改、提示词正确；随后按 MoE `run_SI_local` 的 id/hyp/ref 三列 TSV 参数调用 `python -m getdfmetrics ter --ter_type disfluencytolerant`。原生计数与 CLI 的 reference token 数必须完全一致，DT-TER 相差不超过 0.01pp（CLI 仅保留两位小数）；否则失败，不写成功汇总。

可用 `--data-sources agent_en_us agent_fr_fr` 审计子集，但输出会标记 `complete_agent_suite=false`，不能作为正式 8 集均值。使用 `--variant moe` 审计固定提示对照。

## 本地测试

```bash
PYTHONPATH=plugins/phimm/src:. python -m pytest -q tests/plugin/test_agent_dtest.py
```
