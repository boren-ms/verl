# URGENT24 经验分布模拟与 seed WER 对照

`original-transfer` 的 `--late-gain` 只缩放 donor 的 late RIR，目标响应为 `Hdonor_early + gain * (Hdonor_full - Hdonor_early)`；原 reference 的 early 正规化逆及导出的 clean 均不受该旋钮缩放。默认值 1 保持旧版运算路径，0 则仅保留 donor early，审计中的 late/early 能量比包含 gain 的平方。该参数只能在预注册 dev 上校准，不能用 test 选择。

## 可商用素材准入与独立 holdout

`urgent24_commercial.py` 对 FSD50K 的每个 clip 分别核对许可 URL，不继承数据集整体的 CC BY 标签。
CC0、CC BY 归 A，CC BY-SA 单列 B 且默认不用；NC 排除，Sampling+、ND、未知许可不自动准入。
输出保留原始作者、clip 链接、逐条许可与标签；`eligible_license_only` 只表示许可类型符合，
`approved_for_use=false` 明确要求另行核对原始许可文本、来源身份、音频摘要与 attribution。
该工具不会下载或读取音频，也不会授权使用许可未核验的镜像。

`urgent24_commercial_fetch.py` 是独立的原站核验/内存转运入口：只接受原站当前 A 档许可、
作者、canonical clip ID 和公开 OGG preview 身份同时匹配的候选，保存原页、作者、许可和字节 SHA256。
只转运公开 preview，不访问需登录的原始音频下载接口，不在转运主机解码或落盘音频。
最多 2 个在途请求，连续 5 次 HTTP 403 自动停止，不把失败条目当作已准入素材。

```bash
python -m recipe.phimm.tools.urgent24_commercial audit-fsd \
  --metadata dev_clips_info_FSD50K.json eval_clips_info_FSD50K.json \
  --labels dev.csv eval.csv --output fsd50k_audit.json
python -m recipe.phimm.tools.urgent24_commercial split \
  --meta meta.tsv --seed 20261216 --output holdout.json
```

在远程 CPU 上设置 `CUDA_VISIBLE_DEVICES=`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、
`MKL_NUM_THREADS=1`，使用 `nice -n 19 ionice -c 3`，禁止为许可审计恢复 GPU pool。
holdout 按退化类型 × 有无 RIR × fs 分层且不读取识别结果，完整保存 dev/test ID 与 SHA256；
必须在任何 dev 校准之前归档，test 预测不能进入调参过程。官方 test 的 clean/noisy/meta
整体发布为 CC BY-NC-SA 4.0，仅用于已授权的非商业评测，不能因替换噪声与 RIR 而宣称模拟语音可商用。

本工具不改变现有 `audio_augment`。以官方 **non-blind test** 的 `log/meta.tsv` 为唯一参数分布来源，不能使用 training YAML 代替。原始公开源码固定为 `urgent-challenge/urgent2024_challenge` commit `9f16cef8aed4effc948c22f53598648074ac1d63`，运行时检查 commit 与 tracked 文件干净状态，直接调用官方 `process_one_sample`，避免另写声学处理导致漂移。

## 准备与限制

- 运行全部模拟、测试和解码于独立远程节点；设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 并用 `nice -n 10`，默认串行模拟。
- 用 `uv` 在独立环境安装官方依赖 `numpy scipy librosa soundfile tqdm espnet resampy soxr`，记录实际版本；不要为模拟修改 GPU 评测环境的 baked 依赖。
- `noise.scp`、`rir.scp`、`speech.scp` 每行格式为 `uid sample_rate /absolute/path`；UID 必须有真实来源映射，缺素材直接失败，禁止用白噪声冒充。
- 发布的 `clean` 是 reference，可能已含 early RIR，不是原始 dry speech。严格重放必须给 `--speech-kind dry --speech-scp ... --rir-scp ...`。
- 只有 reference 时使用 `--speech-kind reference --reference-rir-policy substitute-late --rir-scp ...`；保留原参考已有的 early RIR，以替代 RIR 第一次超过峰值 0.1 倍为 onset，对齐后仅叠加 50 ms 以后的 late 部分，按 early energy 归一化，`--late-gain` 默认为 1。这是**替代 RIR 近似**，不是 bit-exact 重现；必须在 `--source-provenance` 记录替代来源，并单独检查 RIR 分组。`preserve` 仅用于不加 late 的诊断对照，不用作完整验收版本。
- 旧 `--sampling tuple` 在 reference 的 `(fs, rir_uid)` 内打乱完整参数元组，dry 模式在 `fs` 内打乱。虽然保留经验联合分布，但会把不同句子放入退化分组，不能作为固定句子分组的新方案。
- 主方案 `--sampling stratified` 固定每条 id、长度、fs、退化类型、RIR有无和5 dB SNR区间。区间内置换连续SNR值，在相同fs及退化类型内置换augmentation参数，因此保留上述边缘经验分布，不宣称所有高阶联合相关性不变。
- 分层方案在整个TUT eval池中重抽噪声文件，DEMAND/WHAM按来源内抽；`noise.scp`需包含完整池。裁剪继续调用官方算法，但RNG使用每条独立的 `noise_crop_seed`。`--keep-noise-uid`仅供主方案失败后的单seed诊断，除保留原始噪声文件外，与同seed主方案的其余参数及裁剪种子完全一致。RIR在RWCP、AIR、RVB2014、MYRiAD_AIL/SAL来源内重抽，记录原始 `reference_rir_uid`。
- “全TUT池”与“经验噪声池”使用同一个分层采样器，仅通过`--noise-scp`分别传入完整3600个TUT UID或官方meta实际出现的795个UID。两池都保留相同的非TUT来源映射，不按WER挑选噪声文件，并使用独立输出目录；每池均完整报告seed0/1/2，不能以跨seed波动放宽官方基准的验收阈值。经验池只保持经验素材支持集，不保持每个噪声UID的出现频率或未声明的高阶联合分布。
- 原始DEMAND与WHAM按官方UID匹配ZIP成员，需校验CRC32、大小、MD5和SHA256并保存许可及来源记录；只下载成员时不能声称验证整包MD5。WHAM为CC-BY-NC-4.0，获取音频前须获得内部非商业使用授权；素材归档及模拟音频不得对外分发。替代来源与真实来源应分别使用新的实验名称，避免覆盖对照结果。
- 找回原始RIR后，`--reference-rir-policy direct-peak --rir-source-provenance ...` 是明确标注的**近似逆**：用原early带符号直达峰及延迟近似恢复dry，再加 `(donor_full-original_early)*dry_estimate`，clean也只替换early差分。逐条对照中donor就是原RIR，仅补late，不二次卷full，不使用BUT替代的gain0.3。RIR交换始终用原uid的early作逆，不能用donor early逆原reference；该方式不保证波形精确。
- `original-transfer` 是频域正规化逆：`reference + irfft(rfft(reference)*conj(Horiginal_early)*(Hdonor_full-Horiginal_early)/(abs(Horiginal_early)^2+λ*max(abs(Horiginal_early)^2)))`，默认λ=`1e-8`。RIR交换时clean用同一个原early逆及`Hdonor_early-Horiginal_early`差分，不能用donor early逆原reference；逐条对照中donor就是原RIR，仅补late。合成活跃截断边界存在误差，不保证精确恢复；固定λ来自信号验证，禁止用WER选择λ。direct-peak近似逆的真实RIR信号审计发现混响尾能量严重放大，保留作失败诊断，不作推荐主方案。UID名称匹配也不等于上游字节身份验证。
- 不使用 codec、packet loss 或独立风噪，官方 test meta 没有这些退化项。

## 生成参数与模拟

以下命令在远程 `/root/code/verl` 内执行，`ROOT` 指本次独立实验目录。

```bash
python -m recipe.phimm.tools.urgent24_simulate plan \
  --meta "$ROOT/meta.tsv" --output "$ROOT/seed0_plan" --seed 0 --speech-kind reference
python -m recipe.phimm.tools.urgent24_simulate render \
  --meta "$ROOT/meta.tsv" --output "$ROOT/seed0" --seed 0 \
  --speech-kind reference --reference-rir-policy original-transfer --rir-scp "$ROOT/rir.scp" \
  --sampling stratified --rir-source-provenance "$ROOT/rir_provenance.json" \
  --clean-manifest "$ROOT/clean_data_zip.jsonl" --clean-root "$ROOT/clean_audio" \
  --noise-scp "$ROOT/noise.scp" --official-checkout "$ROOT/upstream" \
  --source-provenance "$ROOT/source_provenance.json"
```

三个版本固定 seed `0,1,2`，另加 `--official-param` 生成逐条参数对照。不能挑 seed 隐藏失败版本。`--limit N` 只供小样本自测，先对完整 meta 采样后截取，不能把前 N 条当作整体分布。目录已存在时拒绝覆盖。

第三套“固定素材”在 `--sampling stratified` 下同时加 `--keep-noise-uid --keep-rir-uid --keep-bandwidth-params`，逐条保留官方噪声、RIR UID及离散带宽截止档位/滤波方法，仅重抽裁剪 offset、同5dB区间内的连续SNR及同fs/kind内的clipping quantile。三个开关不改变随机数消耗顺序，便于与换素材方案控制变量比较；原始素材缺失时仍必须在provenance中明确标为替代，不能宣称完全复现。全TUT池、795经验池与固定素材三套结果均须保留，分别报告三seed的range和`std(B/A_mean)`，不根据WER选择seed或放宽阈值。

`meta.tsv` 记录每条参数donor、原reference RIR UID及裁剪seed，`audit.json` 记录源码身份、输入meta SHA256、噪声/RIR素材provenance、参数分布、模式限制、已完成条数和完成状态，`data.jsonl` 只在完整成功后生成。输出原采样率PCM16 WAV；逐条参数对照仍用官方 `fileid_N` 的N作裁剪seed。所有素材按各自原始许可及内部非商业限制保存，生成数据和结果不对外分发。

## 解码与验收

配置 `config/v2611_dev/urgent/eval_urgent24_seed.yaml` 固定指定 V2S3A seed、LoRA=0、greedy、H0、单节点8卡。模拟版本用 Hydra override `data.val_data.0.jsonl_paths=<manifest>`，不要依赖 submit.py 未透传的环境变量；data_source 保持 `urgent2024` 以复用同一评分器，每次也解码 clean 下限。提交前保存 resolved Hydra config，核实最终 manifest、模型路径与 H0。

同一代码 commit、模型、前处理、解码配置下基准至少跑2次，逐条输出一致可停；否则需要3次。不要直接用历史9.03%。保留完整生成明细，每条必须有 `asr_detail.extra_info.id`、`n_err`、`n_ref`、`gts`、`output`。

```bash
python -m recipe.phimm.tools.urgent24_wer_report \
  --meta "$ROOT/meta.tsv" --baseline "$ROOT/A1/0.jsonl" --baseline "$ROOT/A2/0.jsonl" \
  --variant "seed0=$ROOT/seed0_eval/0.jsonl,$ROOT/seed0/meta.tsv,urgent2024" \
  --output "$ROOT/comparison.json"
```

每组独立计算 `A_mean`、跑间最大相对偏差 `n`、阈值 `max(2%, n)`；显示 `1-B/A_mean`，判定绝对偏差不超过阈值。各版本使用自身 meta 分组，禁止错用原始 meta 的退化标签。少于100条的组仅展示；A=0或无参考词则相对偏差未定义，不能默认为通过。计数按 `sum(n_err)/sum(n_ref)` 聚合，拒绝缺条、重复条、未知 ID、reference 改动。参数分布吻合不意味着 WER 自动达标，所有调参轮次须保留。

### 补 WHAM 后的固定素材验收

上述 `urgent24_wer_report` 保留历史验收语义。2026-12-16 获准补齐 WHAM 后，另用 `urgent24_seed_variability_report` 对比补齐前后三个固定素材 seed：overall 阈值始终为 2%，各硬分组阈值为 `max(2%, 2 × std(B/A_mean))`。std 使用三个 seed 的总体标准差（`ddof=0`）；同时列出旧三版产生的阈值与新三版自身产生的阈值，以后者判定。不足100条仍只展示，不能把 overall 的门槛随 std 放宽，也不能据结果挑 seed。此门槛衡量本轮经验波动，不保证新的随机 seed 必然满足。

```bash
python -m recipe.phimm.tools.urgent24_seed_variability_report \
  --comparison "$ROOT/current_comparison.json" \
  --old-seeds tut_fixed_materials_fft_seed0 tut_fixed_materials_fft_seed1 tut_fixed_materials_fft_seed2 \
  --new-seeds tut_fixed_alloriginal_fft_seed0 tut_fixed_alloriginal_fft_seed1 tut_fixed_alloriginal_fft_seed2 \
  --output "$ROOT/wham_fixed_acceptance"
```

补齐素材仅替换 WHAM 原始音频，保留 `c623f4a51` 的随机数轨迹、固定 UID/带宽开关与 early→full λ 传递设置。逐条参数及 oracle 为信号诊断对照，不计入三个正式版本；oracle offset 不可用于正式版本。

不足100条且官方WER为0的组只展示绝对WER，收益、相对std及相对阈值标为“未定义”，不能将其当作相对偏差通过；硬门槛组的零基准仍拒绝判定并报错。

## 官方 offset 的 CPU 信号分析

`urgent24_offset_analysis.py --root <缓存目录>`使用官方meta、原始来源provenance、已经通过波形相关验证的offset及波形审计，不使用transcript或WER字段。meta按`csv.QUOTE_NONE`读取，完整性要求1000个唯一ID，避免transcript里的引号被当作CSV跨行引用。只对噪声长于语音的可识别裁剪位置定义`r = offset / (noise_frames - speech_frames)`；短噪声的wrap相位有多解，不冒充唯一的padding offset。

分析前将KS、确定规则及同文件配对信号检验口径归档到`offset_analysis/preregister.json`；相对位置与均匀分布作KS，检查预先列出的常见PRNG/固定位置规则，并输出直方图与关系图。同文件片段比较采用8个独立均匀随机裁剪，指标为RMS、frame energy CV、Silero人声占比、95%频谱滚降及相邻归一化频谱L1变化；无退化组先按noise UID聚合配对差值，再作Wilcoxon与5指标Holm校正，避免重复素材虚增样本量。统一16k投影只用于代理指标，RMS在目标SNR缩放后会抵消，不能由指标差异直接断言ASR更容易。

在已检查负载的远程CPU节点运行下列命令，勿恢复GPU pool。缓存目录包含`meta.tsv`、`provenance.json`、`offsets.json`及`waveforms.json`；信号工具从既有授权Azure归档读取所需原始噪声，逐个核验SHA256，不访问公开下载源。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 19 ionice -c 3 python plugins/phimm/src/recipe/phimm/tools/urgent24_offset_analysis.py --root "$ROOT"
nice -n 19 ionice -c 3 python plugins/phimm/src/recipe/phimm/tools/urgent24_offset_signals.py \
  --root "$ROOT" --workers 2 --archive-prefix "$ARCHIVE/offset_analysis"
```

只有预注册判据触发才修改采样、恢复专用GPU pool；未触发时保留均匀裁剪并停止，不按WER选择offset或seed。缓存只在同一份输入和参数下续跑；切换输入或代理指标时必须使用新目录。

## 可商用候选的信号比较

`urgent24_commercial_signal.py` 提供和既有 TUT 审计相同的五指标：16k、512/Hann、hop256、95% rolloff、谱平坦度、frame energy CV、相邻归一化谱 L1 变化，以及固定 Silero ONNX 参数的人声占比。`urgent24_commercial_noise` 只读取已批准的 Freesound 回执和排除 radio 后的 BUT 清单，按官方每条 meta 的 noise UID 使用次数计权，分别展示 TUT、DEMAND、WHAM，而非用整个 TUT 池替代官方目标。BUT 的 `VUT_FIT_Q301/env_meta_full.txt` 声明第二声源为 FM radio，整个房间的 noise 均拒绝；CC BY 并不能自动解决内嵌广播节目的权利。

极短噪声在重采样后不足 1,024 samples 时，明确记录原始长度并用 wrap 扩至 64ms，保证固定 STFT 至少三帧且非平稳度有定义；不把这个技术扩展当作新增独立素材或人工人声标注。其 Silero 结果受最短 250ms speech 阈值限制，不能由这些 clip 的零占比推断真实无语音。已有 TUT 缓存全部 10s，不受此分支影响。

`urgent24_commercial_rir` 将 174 条官方 RIR 放在 `target_only` 目录，绝不当作 A 候选。目标与 BUT 均核验 SHA256；统一 channel0，测量 Schroeder -5 至 -25dB 线性拟合外推 RT60，direct peak 前后 2.5ms 的 DRR，以及 onset 后 50ms 的 C50。记录 T20 拟合优度、尾部能量及潜在截断，不把短 RIR 的外推 RT60 当作未截断真值。pyroomacoustics 以目标 RT60 分位数和三档 source–mic 距离合成；长 RT60 放大房间以避免 image-source order 上限截断。匹配只用三项信号统计的 IQR 缩放距离，可重复选同一候选，输出分配明细和 ECDF；不读取任何预测或 WER，不等于已经通过解码验收。

为保守处理同房间广播残留，BUT RIR 也剔除整个 Q301，仍保留全部测量记录供审计。可加 `--archive-prefix az://.../commercial/signal` 导出所选自生成 RIR 及 `rir_signal_configuration.json`；BUT 保留既有授权 Azure URI，目标官方 RIR 不进入该配置。配置明确标为仅信号匹配、未经 dev 校准和 WER 验证。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 19 ionice -c 3 python -m recipe.phimm.tools.urgent24_commercial_rir \
  --root "$ROOT/rir" --official-provenance "$ROOT/original_rir_source_provenance.json" \
  --but-manifest "$ROOT/but_rirs.jsonl" --synthetic-count 288
nice -n 19 ionice -c 3 python -m recipe.phimm.tools.urgent24_commercial_noise \
  --root "$ROOT/noise_stats" --meta "$ROOT/meta.tsv" \
  --tut-statistics "$ROOT/tut_pool_comparison.jsonl" --official-paths "$ROOT/analysis_sources.json" \
  --but-eligibility "$ROOT/but_noise_eligibility.json" --freesound-receipts "$ROOT/fetch_receipts.jsonl"
```

两项任务并发时，先完成 BUT RIR 的双 worker 下载，再并行单 worker 合成与单 worker 噪声统计，避免超过两个 CPU worker。缓存仅供相同输入续跑，候选或协议变更必须换目录。`audit-musan` 对当前可见文件逐项连接其子目录 LICENSE，未知或缺失 notice 不准入；`complete=false` 时不冒称已核验 README 声明的 932 条全集，所有发现记录仍 `approved_for_use=false`，待原始来源身份闭环。

### 官方 FSD50K 分卷 Range 路线

`urgent24_commercial_zenodo` 使用 Zenodo record `4060432` 的原始逐 clip metadata、doc 和 ground_truth；先按 record API 的 MD5/长度验证三个完整小包，再读取音频最后 `.zip` 分卷的中央目录。沿每个 member 的 disk/relative offset，仅转运已选 CC0/CC BY member 的压缩 bytes；最多双请求。本机不解码音频，远程 `materialize` 解压后核验中央目录 CRC32 和未压缩长度，计算 SHA256，生成逐条 provenance 和 CC BY `ATTRIBUTION.md`。不把未核验的 relay 回执作为准入。ZIP 跨卷 member 会继续请求下一卷，中央/本地文件名和压缩方式必须相符；任何 CRC、长度、SHA256 或逐 clip 许可异常均拒绝。

`prepare --root` 需要小包、`licenses/fsd50k_official/` 的解压文本、`zenodo_files.json` 官方文件清单及 dev/eval 最后分卷的 65,536-byte `.tail`。`relay --root` 可按本地回执续传；压缩素材目的地固定为本任务的 `commercial/zenodo/compressed/`，不改动训练素材。音频核验在远程运行：

```bash
nice -n 19 ionice -c 3 python -m recipe.phimm.tools.urgent24_commercial_zenodo materialize \
  --root "$ROOT/fsd_official" --receipts "$ROOT/zenodo_relay.jsonl"
nice -n 19 ionice -c 3 python -m recipe.phimm.tools.urgent24_commercial_noise \
  --root "$ROOT/noise_official" --meta "$ROOT/meta.tsv" \
  --tut-statistics "$ROOT/tut_pool_comparison.jsonl" --official-paths "$ROOT/analysis_sources.json" \
  --but-eligibility "$ROOT/but_noise_eligibility.json" --fsd-manifest "$ROOT/fsd_official/manifest.json"
```

`urgent24_commercial_plan` 按五指标的 IQR 距离保留每个目标的最近5个候选，IQR 下限依次为 `0.02/250Hz/0.02/0.25/0.05`，人声占比的平方距离权重为4，其余为1；按 `exp(-distance/2)` 归一化抽样。IQR 使用官方 meta 使用次数加权的目标分布。此阶段不读 transcript、预测或 WER；选池权重、SNR offset、late gain 三类旋钮只能由 dev 校准，不能用 test 反馈重选。不同输入必须使用新输出目录。渲染计划保留原始 noise UID 以保持官方来源分组，SCP 指向新素材；RIR donor 用 `commercial_` 独立 UID，原官方 RIR 仅用于 reference 的 early 正规化逆，绝不充当替代 full RIR。
