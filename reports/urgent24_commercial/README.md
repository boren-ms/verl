# URGENT24 两套替代噪声实验

## 身份与边界

- 工作分支为 `exp/urgent24-sim`，base commit 为 `628afbfd44ea35f2ba27991cb5251d17e1253bde`。
- ASR、信号匹配及模拟器工具运行版本为 `6934326c6309bbac18f7a0b49edd026c9c40a23b`；此目录保存本轮编排脚本与冻结配置，不改变模型或解码算法。
- 完整中文报告为 `/tmp/urgent24_commercial.md`，证据归档在 `az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/`。
- 方案 A 仅使用许可及音频身份闭环的公开可商用替代噪声/RIR。方案 B 按主人明确授权加入内部 ghost 训练噪声，不据此宣称该内部数据具有公开商用许可；esc50 原始整库许可仍为 CC BY-NC 3.0。
- URGENT24 clean/noisy/meta 为 CC BY-NC-SA 4.0，本轮仅作评测、统计及reference，不构成整体可商用训练语料。

## 冻结与验收

固定 `holdout.json` 按退化类型×有无 RIR×fs 分层为 dev/test 各500条。先在dev校准并保存冻结回执，再生成seed0/1/2全量；不得按test回调参数。方案 A 的三个dev偏移为0/+1/−1 dB，最终选择共同−1 dB；方案 B 的两点dev为0/−3 dB，第三点仅由dev线性求根，实际选择见 `freeze_ghost.json`。category weights固定1，late RIR gain固定1，λ逆正规化为1e−8。

方案 B 于2026-12-16 15:51 PST冻结为共同−1.5 dB。`freeze_a.json`、`freeze_b.json`保存选择过程；可直接传给planner的knobs分别为 `plugins/phimm/src/recipe/phimm/config/v2611_dev/urgent/commercial_a_knobs.json` 和 `commercial_b_knobs.json`。这些是实际完成的冻结实验配置，不预先代表通过完整test验收。

收益统一为 `1 − B/A`。全量 overall 的 A 固定为9.04467%；其他 A 为官方 noisy 三次对应分区/组的均值。overall绝对收益门槛2%，分组门槛 `max(2%, 2 × std(B/A))`，std使用ddof=0；不足100条的非overall组仅展示。以test半为主，不能用三seed平均掩盖单seed失败；item141非商业素材仅作参考。

## 本轮结果

方案 A 和 B 均未通过 test 半的三版全部硬门槛，冻结配置只供复现，不是达标配置。test 的官方 A 为8.36739%；A 的 seed0/1/2 WER为8.29211/8.05550/8.72231%，收益 `1 − B/A` 为+0.900/+3.728/−4.242%；B 的 WER为9.16326/8.65778/9.18477%，收益为−9.512/−3.470/−9.769%。不得根据这些test结果追加调参，也不能将A本轮dev候选范围过窄的失败推断为所有公开商用素材均不可达标。

item141参考必须读取最终补齐WHAM的 `tut_fixed_alloriginal_fft_seed0/1/2.jsonl`，不能使用补齐前的 `tut_fixed_materials_fft_seed0/1/2.jsonl`；报告编排会校验参考整体身份。

冻结参数去esc50的seed0消融：test WER为9.23855%，收益 `1 − B/A` 为−10.411%；full WER为9.52817%，收益为−5.346%。相对B seed0的WER变化分别为+0.07529和+0.03235个百分点，并未修复未达标；只有一个seed，不能据此作“完全无影响”的统计结论。

2026-12-16 16:12 PST完成结算：专用pool已观察 `spec.pause=true`、`existing_pods=0`；总占用保守上界10.951316 GPU h/20 GPU h，其中Ray作业（包括失败）合计8.564031 GPU h，两者不相加。本会话的30分钟监控已停用，不影响其他会话定时任务。

## 复用

归档的 `REPRODUCE.md` 给出工具级命令，`fsd_official/manifest.json` 和 `fsd_official/ATTRIBUTION.md` 保留逐条许可、署名、来源及SHA256。`rir/rir_signal_configuration.json` 固定RIR映射，`plans/<name>/` 固定SCP、meta、选择记录及knobs；`freeze.json`、`freeze_ghost.json` 记录dev选择过程。`acceptance*.json/.md` 给出三个分区的完整验收与去esc50单版消融。

本目录的脚本是**本轮精确审计编排**，Azure前缀、临时根目录、pool和submission ID有意绑定本实验。新实验必须先选择新的目录、Azure前缀和submission ID，不能直接运行以覆盖本轮数据，也不能把已存在的Ray结果当作新解码。内部噪声按manifest中确定的首个chunk/index取样，保留SHA256；AED_8k未用，esc50 valid缺失的chunk也未冒充可用。

CPU仅在远程隔离checkout执行，`nice -n 19 ionice -c 3`，数值线程1、最多2worker。GPU仅使用 `seed-s3v2-enus-n1-critical`，本轮总上限20 GPU h，包含启动、模型加载、失败重试、空档和归档；脚本18 GPU h软停止。原始结果归档后立即暂停专用pool，再做CPU报告。

`decode.py --attempt 2` 使用独立retry submission/experiment名称，保留失败日志与作业计时，不覆盖已失败尝试。只允许在核实失败原因后显式重试，不自动重启Ray或改变评测参数。
