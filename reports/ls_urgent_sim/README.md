# LibriSpeech URGENT 模拟

base commit：`92f3588e2d2b17c0b35c0fa30d48d7e4e77452d3`。
URGENT 模块、报告工具和测试移植自 `79d1f782c`。

## 可复用入口

输入 JSONL 每行至少包含唯一稳定 `id` 和 `audio_path`，`text` 等其他字段原样保留。
音频可以是本地文件、Blob 文件或 `audio.zip!offset:length`；相对路径可用 `--audio-root`。
`--audio-root` 对 ZIP 输入表示本地 archive 所在目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 19 ionice -c 3 python -m recipe.phimm.tools.ls_urgent_simulate \
  --manifest /path/to/data.jsonl --output /path/to/new/output \
  --meta /tmp/urgent24_offset_task/meta.tsv \
  --material-root /tmp/urgent24_commercial \
  --noise-selection /tmp/urgent24_commercial/plans/cal_minus/noise_selection.json \
  --freeze reports/urgent24_commercial/r2/freeze.json \
  --official-checkout /tmp/urgent24_commercial/eval/urgent24_official_survey \
  --seed 0
```

素材由 item 147 归档恢复，`candidate_statistics.json` 与 RIR statistics 中的
`local_path` 必须指向已校验的本地素材。固定使用 213 条已选噪声及原 UID 映射，
不从全部 489 条候选重新挑选。FSD50K 逐条许可和署名见归档 `materials/`；
BUT 和 pyroomacoustics 许可随素材归档保存。

每条输入按 `seed + id` 的 SHA256 派生独立 RNG，等概率抽取一条完整 URGENT meta
donor，保留其联合参数；因此改变顺序、分片或并发不改变该句的模拟。
有 RIR 时对干声直接卷积完整可商用 RIR，按原长度截断，不使用 λ 逆。
early RIR reference 仅用于诊断，clean WER 分母始终是原始 LS。
输出采样率不高于 16k，仅保留低于输出采样率的带宽限制。

输出目录须不存在。`data.jsonl` 只在整份完成时原子发布；`plan.json` 逐条保存
donor、来源、冻结 SNR 偏移、原始及实际退化参数。
`audit.json` 保存覆盖、输入 SHA256、实际比例、时间和字节数。
前 12 句额外保存 early reference 和信号统计。

## 第 1 步脚本

- `step1.py` 在远程准备四个 split，以最多两个单线程进程渲染、打包和归档。
- `gpu.py` 沿用 `eval_urgent24_seed`，一次模型加载解码六组 test，dev 不解码。
- `launch_gpu.py` 恢复并最终暂停专用 pool，记录 4 GPU h 账本。
  `--continue-existing` 保留既有计费，只用剩余预算恢复失败的启动。
  正常排队的 0 pods 不产生新的 GPU 计费，取得资源后预留 150 秒停止及暂停。
- `admission_guard.py` 由本地单次截止 cron 调用，2026-12-16 23:00 PST
  仍未获 GPU 时核对 pool 身份并中断本轮 launcher，核验 Paused/0 pods 后唤醒原线程交付。
  已分配时继续原预算内解码；日期过期时不执行，避免残留 cron 在以后误操作。
- `signals.py` 比较官方配对音频和 LS 样例的相同信号指标。
- `report.py` 严格配对逐句计数，分别报告实际类型和原 donor 类型分组。

WERR（收益）= `1 − WER_noisy / WER_clean`，A 为同一数据集、同一组的 clean。
主人确认的主门槛为 `|WERR_LS / WERR_U − 1| ≤ 15%`，两个 seed 都须通过，
test-clean 和 test-other 分开判定。URGENT 复用已有结果，不重新解码。

本轮只估算第 2 步：新训练数据全部使用模拟 LS noisy，不混原 v2d_eurs 数据或 LS clean，
不执行训练集渲染和训练。旧配方的 20,424 条 noisy_ls 预算只作为规模对照。

归档：`az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/`。
最终中文报告：`/tmp/ls_urgent_sim_step1.md`。

## 本轮阶段结果（2026-12-16 PST）

八份test/dev模拟共22,252条已生成并归档，远程回归115 passed。
首轮GPU因六组新增data_source漏配scorer失败，已修复并通过六组真实scorer回归。
恢复轮未在预算保留线前完成16,677条解码；21:47:36 PST已核验专用pool Paused/0pods，
累计保守计费3.726211 GPU h，未突破4 GPU h。
URGENT收益WERR = 1 − 9.0447/4.0766 = −121.8687%，A为官方clean运行均值。
LS及各分组WERR尚无法计算，一致性未判定，后续解码需协调者另行安排资源和预算。
详细失败、恢复及资源证据见归档中的`attempt1/`、`attempt2/`及`gpu_clock.json`。
