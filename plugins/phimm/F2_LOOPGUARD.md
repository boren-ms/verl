# F2 循环惩罚

更新时间：2026-12-19 PST。

代码 base：`origin/boren/main_2611_dev` 的 `b863ebc9bf2b4c4100b6a4f32d5dcef4affcb924`。

## 开关与边界

- `asr.loopguard.enable=false`（默认）：recipe 直接调用原始 advantage 路径，不读写额外 TQ 数据、不检查或转换奖励，也不新增监控项。
- `asr.loopguard.enable=true`：仅影响训练中 KL 之前的 ASR 最终 outcome reward；scorer 分项、greedy baseline、loss mask 与后续 KL 路径不变，验证不应用惩罚。
- 组为同一 prompt UID 下的 n 个随机采样 session；使用完整训练 batch 中的 TQ key 分组，不依赖 batch 行顺序。每条采样可含多段，任一段触发则整条采样的所有段应用惩罚。
- 最低分取**惩罚前**组内所有采样的原始最终奖励，**包含触发采样**。全组触发时全部取此 min，不额外扣分，不使用 greedy 分数；ReMax 仍减原来的 greedy baseline，因此全组触发不代表 advantage 必为 0。
- 每段完整生成 token 数 **≥ 768** 即触发，含 EOS 与 format header，不按 loss mask 裁剪，不把多段长度相加。768 是本实验的固定检测阈值，应保持 rollout 上限为 768。
- 每段使用模型生成的 **token IDs** 的重叠滑动 5-gram，重复率为 `1 - unique_5grams / total_5grams`；少于 5 tokens 时为 0，严格 **> 0.5** 才触发。包含 EOS/header，不解码、不按词切分、不跨段拼接；这是新定义的训练指标，**不是此前离线评测的 rep5**，二者不可直接比较。
- padding 不参与 min 或监控统计，但对应副本保持奖励同步。要求 ASR 各段共享一个有限的、稀疏 terminal outcome reward；遇到 per-segment counterfactual reward 或 dense reward 时拒绝运行，避免静默改写其他奖励项。

## 使用与共享监控

在 S1 的训练命令末尾添加 `asr.loopguard.enable=true` 即开启 F2；不需要修改核心 trainer、scorer 或启用 GPU 单测。

S1 可独立使用下面的纯 Python helper，输入必须是**单段原始生成** token IDs，不是解码后重新 tokenize 的文本，也不是按 loss mask 筛选的 token：

```python
from recipe.phimm.agentic.loopguard import response_loop_metrics

check = response_loop_metrics(response_ids)
```

返回 `token_count`、`hit_token_cap`、`token_rep5`、`high_repetition` 与 `triggered`。训练启用 F2 后还记录 `loopguard/groups`、`loopguard/samples`、`loopguard/penalized_samples`、`loopguard/all_triggered_groups`、`loopguard/capped_segments`、`loopguard/repeated_segments` 和逐段平均 `loopguard/token_rep5_mean`；注意段数和采样条数不是同一计数。

## CPU 验证

```bash
PYTHONPATH=plugins/phimm/src:plugins/qwen35_audio/src:. python -m pytest -q plugins/phimm/tests/test_loopguard.py
```

测试覆盖默认关闭逐位不变且不访问 TQ、767/768/769 边界、严格 0.5 阈值、重复触发、全组触发、无触发、多 prompt/多段乱序、padding、非法奖励，以及 recipe 写回仅包含 `rm_scores`。该测试已接入现有 `ASR speedup CPU regression` workflow；不执行训练。

本机复用了已有 uv 管理的 Python 3.12 环境，未安装新依赖或复制模型。该测试文件 34 项通过；`ruff`、`ruff-format`、`mypy`、配置生成、docstring、device API、DataProto、命名、uv 分支和 compileall 检查通过，`git diff --check` 通过。

根据 PR #52 的 codex COMMENT 审阅补充 6 项参数化集成回归：显式构造 767 个生成 token + EOS；零 loss-mask 的前缀或整段仍参与长度/重复检测；独立 UID、极低分且高重复的 synthetic padding 不污染真实组的 min 或统计。内存 TQ 和父类衔接调用生产 `compute_grpo_outcome_advantage`，验证惩罚后奖励 `[-0.25, -0.25, 0.5]` 对应实际归一化 advantage 约 `[-0.577349, -0.577349, 1.154698]`，零 mask 位置 advantage 为 0；关闭开关时与原始真实 GRPO 输出逐位一致，且不写回奖励或新增监控。该回归不是完整分布式 trainer 端到端测试，不覆盖真实后端 EOS 产生过程或 TQ 服务性能。

按现有 `ASR speedup CPU regression` workflow 的 11 个测试文件执行完整同集回归：535 passed，7 warnings，耗时 92.58 秒。警告来自已有可选 engine 缺失和依赖弃用，无 GPU 或训练。

完整 pre-commit 未全部通过：base 已有 5 个文档缺少 `Last updated`、`.github/skills/ppt-master/scripts/svg_to_pptx/native_objects/formula_run_properties.py` 缺 license、`tests/skills` 和 `tests/recipe` 不符合现有 test layout 检查；这些路径相对 base 均未修改。跳过这三个既有失败钩子后，其余钩子全部通过，没有顺手修改无关文件。

## 人工审阅

人工逐行审阅待办：人类提交者仍需逐行理解和审核所有变更，并亲自运行相关测试后再决定是否合并。该代码使用 AI 辅助编写，Draft PR 不自动合并；S1 base 已定为 main_2611_dev + PR #51，按协调者要求本 PR 暂不 rebase。
