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
默认前 12 句额外保存 early reference 和信号统计；训练准备传
`--reference-count 0`，不保存 reference，noisy 波形与原入口一致。

## 第 1 步脚本

- `step1.py` 在远程准备四个 split，以最多两个单线程进程渲染、打包和归档。
- `gpu_retry.py` 和 `phase_trainer.py` 沿用 `012002a7c` 的模型、greedy 和输入，
  一次模型加载先跑六组各 20 条真实音频预检，再逐组解码六组 test，dev 不解码。
  scorer、results 写出、覆盖及 SHA256 全通过才提交 `complete.json`。
- `launch_retry.py` 使用独立新 5 GPU h 账本，旧账本不参与。
  0pods 排队不计费，4.6 GPU h 未完成即停止并暂停，只接纳已完整提交的组；
  2026-12-17 02:00 PST 未获 GPU 则暂停交回，完成后核验 Paused/0pods。
- `report_retry.py` 收集完整组，配对同组 clean，生成允许部分完成的中文报告。
- 旧 `gpu.py`、`launch_gpu.py` 的 4 GPU h 账本仅保留历史，不用于新一轮。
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

新增授权仅准备约 100 步用量，不提交训练：按完整 281,241 条训练母体的 split 比例，
固定抽样 seed=20261217，抽取 12,800 条，配额为 1,299 / 4,734 / 6,767。
只生成模拟 seed0 的一版 16k noisy，不保存 reference，不混 LS clean 或 v2d_eurs 原数据。
全量训练集仍只估算，旧配方的 20,424 条 noisy_ls 预算只作为规模对照。

`train100_source.py` 仅读固定镜像 revision 的 id/text 列，建立并核验完整母体。
已有 TSV 与 Blob 只有 280,393 条，不能直接使用；脚本仅补取入选且 Blob 缺失的原始 FLAC。
完整母体、选中清单、seed、镜像 revision、补齐原音频 SHA256 均归档。
准备清单后，在独立远程 checkout 用单进程运行：

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
nice -n 19 ionice -c 3 python -u -m reports.ls_urgent_sim.train100 all
```

工具读取归档清单、渲染、逐条核验 16k mono PCM16、打包并生成逐句许可表，
上传后回读 manifest 与许可条数、整卷 SHA256；真实音频小时数和 CPU 秒/条见 `summary.json`。
`all` 最后逐条核验 ZIP range payload 的 SHA256 和帧数，要求
`summary.zip_index_verified_count=12800` 才交付。offset 取真实 local header，
包含超过4GiB的 Zip64 情形；可单独用 `train100 repair_index` 核验已有音频卷并重发索引，无需重渲染。
归档：`az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/train_100step/`。

归档：`az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/`。
最终中文报告：`/tmp/ls_urgent_sim_step1.md`。

## 已核验结果（2026-12-16 PST）

八份test/dev模拟共22,252条已生成并归档，远程回归115 passed。
首轮GPU因六组新增data_source漏配scorer失败，已修复并通过六组真实scorer回归。
旧恢复轮未在预算保留线前完成解码，旧计费3.726211 GPU h，只保留历史。
新增独立预算轮六组16,677条均Ray SUCCEEDED，120条预检用时25.3秒。
22:15:17 PST已核验专用pool Paused/0pods，新账本2.383240 GPU h，未突破5 GPU h。
URGENT：WER 4.0766% → 9.0447%（收益 −121.87%），A为官方clean两次运行均值。
LS 的 A 为同一 split 原始 clean：

| split | seed0 | seed1 |
|---|---|---|
| test-clean | WER 1.1717% → 3.9830%（收益 −239.94%） | WER 1.1717% → 4.5245%（收益 −286.15%） |
| test-other | WER 2.5189% → 9.1255%（收益 −262.28%） | WER 2.5189% → 9.0536%（收益 −259.43%） |

两 split 的两个 seed 均未落在 −140.15% 到 −103.59%，按约定门槛均不一致。
本轮逐句结果、预检、有效配置与资源证据见归档 `retry5g_20261216/`。
训练样本准备的最终状态、实测时间及回读校验以 `train_100step/summary.json` 和中文报告为准。
