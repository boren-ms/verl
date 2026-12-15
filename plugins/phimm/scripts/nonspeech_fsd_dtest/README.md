# 非语音 FSD DTEST

数据准备和分析用的脚本。评测配置、分析报告和完整用法见
`plugins/phimm/src/recipe/phimm/config/data/val_data/inhouse/nonspeech_fsd.md`。

- `prepare.py`：从 MoE 的 `test.jsonl`（16k 和 8k）生成派生 manifest，写出 `catalog.json`。加 `--publish` 时发布到 orngwus2cresco。
- `download.py`：用缓存的 SAS 下载或列出 blob（`get` / `ls`）。默认缓存是 `~/.sas/azure_blob_sas_cache.json`，可以用 `--sas-cache` 覆盖。不会打印 sig。
- `extract_si.py`：从两份 SpeechInsights `UtteranceResults.json` 抽出 `si_emptytx_ins.json`。
- `analyze.py`：复现 seed vs V4A 的误输出分析，输出 markdown。`--data-dir` 默认是 `tmp/nonspeech_fsd`。
- `uuid_labels.tsv`：uuid 到 FSD50K 标签的映射。做法是音频互相关匹配 FSD50K dev，标签取自 Zenodo 上的 `dev.csv`。
- `validate.py`：新链路验证。`export` 在 GPU 节点上导出 verl 的逐条结果；`compare` 在本地把它们和 MoE 的 lid1/lid2 输出对比，算 SER、逐条一致率、时长切片和环境声子集。
