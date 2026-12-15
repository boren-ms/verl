# 非语音 FSD DTEST

数据准备和分析用的脚本。评测配置、分析报告和完整用法见
`plugins/phimm/src/recipe/phimm/config/data/val_data/inhouse/nonspeech_fsd.md`。

- `prepare.py`：从 MoE 的 `test.jsonl`（16k 和 8k）生成派生 manifest，写出 `catalog.json`。加 `--publish` 时发布到 orngwus2cresco。
- `download.py`：用缓存的 SAS 下载或列出 blob（`get` / `ls`）。默认缓存是 `~/.sas/azure_blob_sas_cache.json`，可以用 `--sas-cache` 覆盖。不会打印 sig。
- `extract_si.py`：从两份 SpeechInsights `UtteranceResults.json` 抽出 `si_emptytx_ins.json`。
- `analyze.py`：复现 seed vs V4A 的误输出分析，输出 markdown。`--data-dir` 默认是 `tmp/nonspeech_fsd`。
- `uuid_labels.tsv`：uuid 到 FSD50K 标签的映射。做法是音频互相关匹配 FSD50K dev，标签取自 Zenodo 上的 `dev.csv`。
