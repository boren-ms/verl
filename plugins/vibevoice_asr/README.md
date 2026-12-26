# D1、D2、D3 的最小 MOSS 依赖

代码基于 `abfea698540c7eaeea8ee725019d483485a4cb75` 的主干。主干没有 MOSS diarization 运行库，本目录从 `51c25206633db73a6b126d1ba04932f9c30829d3` 仅引入实际入口的传递导入依赖，逐文件来源和必要性见 [IMPORT_PROVENANCE.json](IMPORT_PROVENANCE.json)。保留第三方 CAM++ 和已有 scorer 的源文件，不为 lint 改写这些冻结模块；本目录的 Ruff 排除清单只列这些来源文件，新实验代码照常检查。

D1 在远程隔离 CPU 目录使用 `tools/diarization/d1_mbr_precheck.py`，以 R6 的清单核验 R4 输入，调用冻结 scorer 计算候选之间的方向性距离。MBR 的选择不读取真实参考；真实参考只用于 oracle 和最终评估。

D3 通过 `tools/diarization/d3_prepare_counts.py` 从冻结参考 SegLST 统计实际 600 s 输入窗内的人数。`moss.window_decode` 仅在官方用户文本末尾追加一句人数，保存逐窗的真实人数、提示人数和实际 prompt。`--speaker-count-offset -1` 遇到 K=1 会报错，须事先使用审计产生的 eligible session 清单；不对不完整 session 假装执行完整 M2。默认不提供人数清单时保留原 prompt。

600 s M2 使用与 v2 相同的 `--min-tail-seconds 300`，并显式设置 `MOSS_TD_MAX_AUDIO_S=960`；`run_node.py` 沿用原时长平衡、SHARD_SEED 分片与解码顺序。D2 的 `d2_sample.py` 校验全部 1768 窗的冻结 SHA，采样 greedy 与 T1.0 n8，不重新抽取 R4 子集。

本目录未引入无关的 VibeVoice HF/vLLM 集成，也没有合并旧实验分支。运行环境和模型保持已验证的不可变 image 与冻结模型；不在借用的 D1 宿主安装依赖。
