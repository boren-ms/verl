# E1 / E2 / E3 的最小 MOSS 依赖

本研究线基于 `origin/boren/main_2611_dev` @ `868651efb0b43e6e489e43ec9e8a6b5f7ac21431`。主干没有 MOSS diarization 运行库，从 PR #71 的已验证闭包及 PR #47 的 loop guard 复用必要模块；逐文件来源和理由见 [IMPORT_PROVENANCE.json](IMPORT_PROVENANCE.json)。保留第三方 CAM++ 与冻结 scorer 的代码及其已有 Ruff 排除清单。

E1 的入口在 `tools/diarization/e1_*.py`：转换直接复用 scorer 的 AMI gap≤1s 合并，目标按真实 seed 输出对齐，六个原始空参考窗仅监督 EOS；native SFT 使用 response-only CE、LoRA64/128、merge=true、lr1e-5 constant，KL只记不止损，1768窗完整单epoch221步。每25步同步保存，s25/50/100暂停中检；推进超过25步需要显式通过质量保护。

600s M2 沿用 `--min-tail-seconds 300`、`MOSS_TD_MAX_AUDIO_S=960` 和冻结 CAM++ linking。E2 增加 `window_decode --window-offset-seconds 0|200|400`；非零偏移先生成短 `[0,offset]` 前缀窗，再在剩余音频上切窗及合并短尾。`--loop-guard` 默认关闭，实际本线基线和对照均显式开启，与 PR #47 使用相同 `GuardConfig` 与半窗重解码。

没有新建 token 或其他凭证；不设置 `VLLM_ALLOW_INSECURE_SERIALIZATION`。新代码首次运行使用新的 `VLLM_CACHE_ROOT`。中文实验报告、完整数据来源和资源账本在 asr-exp-results 的 `diar-grpo/runs/600s-next-20261219/line5-other-methods/`。
