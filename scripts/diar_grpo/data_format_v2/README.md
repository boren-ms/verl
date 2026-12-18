# MOSS diarization RL 数据格式 v2（研究线）

Last updated: 12/18/2026（PST）

每行是一条同会话、相邻多个音频窗口的轨迹，仅含 `id`、`language`、`audio_length`、`audio_path`、`text`、`segments`、`source`、`session`、`offset`、`speaker_map`。`audio_path` 是长音频 ASR 通用的 `wav#a%:b%` 列表，数据集复用 `ASRDataset` 拆窗，音频通过通用 `load_audio` 加载。旧数据不能直接送入新数据集。

`segments` 是奖励的唯一参考，保留 AMI 原始词级、AliMeeting/AISHELL-4 原始 TextGrid 句级标注，时间相对轨迹起点。`text` 只供人读和 SFT；不含窗外上下文，奖励不读它。说话人按轨迹内出现顺序编码，随后补上下文独有说话人；`speaker_map` 的原始标签去掉尖括号。

为了在轨迹边界正确合并 DER 参考并计算 collar，导出保留与轨迹前后 2 s 区域相交的、同说话人间隔不超过 2 s 的完整连通链，链内所有原始细粒度段都保留。因此 `segments` 可有负时间或超过 `audio_length` 的结束时间，链式上下文可能超过 2 s；2 s 是支持的最大合并间隔和最大 DER collar，不是截断链的固定宽度。窗外段只参与 DER 合并及边界 collar，cp 仅选中点落在窗口内的词；不新增上下文字段。奖励配置任一合并间隔或 `der_collar` 超过 2 s 立即报错。

## 奖励口径

训练默认 `asr.moss.reward.protocol=v2`：原始标注精度、中日韩泰按字符、英文按词、采用 `gap <= threshold` 合并；阈值为 0 时，同一说话人相接或重叠段仍合并，不跨正间隔合并。其他默认参数：

```yaml
asr:
  moss:
    enable_prefix: true
    reward:
      protocol: v2
      der_collar: 0.25
      der_include_overlap: false
      ref_merge_gap_s: 0.0
      ref_merge_gap_s_by_source:
        ami_train: 1.0
      w_der: 0.5
      w_cpwer: 0.5
```

`protocol=legacy` 仅用于复现历史 R-win：DER 先恢复绝对时间，正阈值时严格 `< gap` 合并，阈值为 0 时保持历史不合并，按旧 RTTM 对 start、duration 分别 `.3f` 量化，再按旧轨迹边界裁切；文本使用汉字按字、Latin/数字按整词的历史混合分词。两套口径都保持错误率截断为 1，任一窗口解析失败令整条轨迹奖励为 0。每个生效的 source/language 配置以 WARNING 写入训练日志，在默认日志级别下可见，重复配置不重复输出。去掉 CAM++ bank 后 `R_linked` 不可用，仅支持 `linked_rl_win`；不要使用历史 `linked_rl_main`。

新实验必须用同一新口径重新打分对照作为 baseline，不能直接与历史奖励数字比较。主口径附表使用 `der_collar=0`、`der_include_overlap=true`，不会启动或改变训练。

## 示例前缀

轨迹第一个窗口没有前缀，从第二个窗口起仅使用本轨迹之前窗口的输出选示例；`enable_prefix=false` 可整体关闭。数据不存示例、bank 或 next_global。现有 PX 测试流程的第一个窗口带历史前缀，与本训练流程不同；固定 rollout 离线打分回归不比较这项解码变化。

## 导出与冻结输出回归

在既有远程节点空闲 CPU 上执行，事先检查 `bls`，不新建 pool，不启动训练。以下 `$ROOT` 是无凭据的 blob 根路径；不要在命令或报告中放 token/SAS。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=plugins/vibevoice_asr/src
nice -n 19 python scripts/diar_grpo/data_format_v2/export.py \
  --root "$ROOT/p3v3" --output /tmp/diar-format-v2/output
nice -n 19 python scripts/diar_grpo/data_format_v2/regress.py \
  --root "$ROOT" --v2 /tmp/diar-format-v2/output/p3v3_train.v2.jsonl \
  --legacy-code /tmp/legacy_rl_score.py --output /tmp/diar-format-v2/regression \
  --sessions /tmp/diar-format-v2/output/sessions.jsonl
nice -n 19 python scripts/diar_grpo/data_format_v2/diagnose.py \
  --input /tmp/diar-format-v2/regression/per-window.jsonl \
  --output /tmp/diar-format-v2/regression/causes.json
```

`legacy_rl_score.py` 应取原 PR #17 对应 commit 中的旧评分器。`sessions.jsonl` 仅用于导出来源追溯与可选诊断，生产奖励不读取它。导出校验原输入 SHA256 前缀 `12fe2ddf`、4116 条，并输出新文件完整 SHA256、来源/会话/窗口计数。回归比较固定 rollout 的每窗口 DER、cpWER/cpCER、奖励，以及生产轨迹奖励和 invalid 零分，绝对容差固定 `1e-12`，不一致不得宣称通过。
