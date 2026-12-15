# 长历史验证实验脚本

本目录仅服务于 `exp/longform-long-history` 的 v2d_eurs@1400 推理研究，不应合入 main。

- `analyze.py`：完整性与上下文审计采集、预检口径内容词分析、按录音配对 bootstrap（2,000 次，seed 0）。
- `legacy_rescore.py`：冻结旧 HF normalizer、整录音 compound-aware 精确重打分；只允许离线使用。
- `legacy_normalizer/`：三份源码逐字节冻结自 `bbd5f52d3`，加一个不改变行为的 package shim。
- `preflight_reference.py`：只读复制自预检脚本；调用内容词分析时覆盖 normalizer 与 STOP，确保主分析使用旧口径。
- `archive_job.py`：只读归档本任务作业状态、日志、有效配置、checkpoint 元数据和打分依赖。
- `make_tables.py`：从已归档 JSON 生成中文表格与机器可读摘要，不重新打分。

远程 CPU 命令使用 `nice -n 10`，并设置 `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=2`，精确重打分最多 2 个进程。运行示例：

```bash
python reports/long-history-20261215/analyze.py /tmp/long-history-analysis collect H2 H4 H8 Hall
python reports/long-history-20261215/legacy_rescore.py /tmp/long-history-analysis H2 H4 H8 Hall
python reports/long-history-20261215/analyze.py /tmp/long-history-analysis content H2 H4 H8 Hall
python reports/long-history-20261215/analyze.py /tmp/long-history-analysis bootstrap H4 H8 Hall
python reports/long-history-20261215/archive_job.py /tmp/long-history-analysis H2 H4 H8 Hall
python reports/long-history-20261215/make_tables.py /tmp/long-history-analysis
```

正式结果与方法限制见 `/home/boren/code/asr-exp-results/longform-asr/long-history-20261215.md`。不提交 cluster-wide pod / node 原始快照，避免把无关训练信息带入实验交付。
