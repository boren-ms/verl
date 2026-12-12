# Research-line report template (asr-exp-results)

Use for results that go into `asr-exp-results/<line>/` (the default for research-line work):
one folder per run `runs/<exp>-<YYYYMMDD>/README.md` plus the line summary `<line>/report.md`
and one line in `INDEX.md`. Write in Chinese; keep code, paths, config keys and metric names as
is. Every number must trace to a file under `data/` and to an exact run ID / result path.

## `runs/<exp>-<YYYYMMDD>/README.md`

```markdown
# <exp>：<一句话说明改了什么>

## 目的
要回答的问题；对照组（baseline run 和步数）；预先写下的继续 / 止损条件。

## 配置差异
| 键（effective config 全名） | baseline | 本实验 | 说明 |
|---|---|---|---|
（只列不同的键；完整 diff 在 `provenance/config_diff.json`）

## 主表
| 数据集 | baseline | 本实验 | 差（pp） | 95% CI | 显著 |
|---|---|---|---|---|---|
| ... | 8.453 | 8.485 | +0.032 | [+0.020, +0.044] | 是 |
| 三集均值 | | | | | |
CI：按录音（或会话）配对 bootstrap，`<reps>` 次，seed `<seed>`，95% 百分位；
`python -m recipe.phimm.analysis.bootstrap ...`，输出 `data/bootstrap.csv`。
打分器：verl commit `<sha>`（含 / 不含 `de22ea9a`、`ab6d6ee9`），归一化，MeetEval 版本（diarization）。

## 结论
2–4 条，每条带数字和 CI；区分观察到的事实与推测；说明是否满足继续条件。

## 资源
GPU 时（按 GPU 数 × 墙钟累加，包括失败的提交）；pool 名称和是否已暂停。

## 复现
| 项 | 值 |
|---|---|
| Run ID / submission ID | |
| checkpoint | `az://...global_step_<N>` |
| 结果路径 | `az://.../val_data_gen/<corpus>/<step>.jsonl` 等逐条结果文件 |
| 代码 | verl 分支 + commit |
| 分析命令 | `scripts/` 下的脚本或上面的模块命令 |
```

`data/` holds the CSV/JSON behind every table (`wer_summary.csv`, `bootstrap.csv`, D/S/I,
bins). `provenance/` holds effective configs, metrics JSON and job status. Do not commit raw
internal transcripts; integer counts and hashes are enough.

## `<line>/report.md`

Newest round first. Per round: date, the question, a main table with CI (same columns as
above), 3–5 conclusions, links to `runs/*/README.md`, GPU hours and what is left. Update the
line's row in `INDEX.md` (status, latest result with CI, next step, compute in use) and add one
dated line under the rounds list.

## Mandatory fields checklist

- Purpose and baseline; config difference table (difference-only).
- Main table with paired-bootstrap 95% CI and the resampling unit.
- Scorer / normalizer version; for diarization the collar / overlap setting.
- Conclusions tied to numbers; incomplete evaluations named as gaps, never filled in.
- GPU hours; run IDs; exact result paths.
