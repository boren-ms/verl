# DAIS-2 测试集与离线打分

本目录不运行模型，不调用 GPU。真实数据遵守 HF gated 许可，只能放内部存储；不要提交数据、转录文本、凭据或评分输出。

## 固定依赖

官方工具包使用 `withdavid-ai/dai-asr-i18n` commit `8b142ae2115a8f70785efc42d492034170a578f5`（2.2.0），需要 `.[audio,speaker]`。`meeteval==0.4.3` 仅用于口径对照。应保存实际 checkout commit、`uv.lock`、下载 receipt 与文件 SHA256，不能只凭包版本证明来源。

转换 receipt 与评分输出包含实际安装 provenance：优先读取 `direct_url.json` 的 VCS commit，本地 editable 安装读取 checkout HEAD 并拒绝 tracked 修改；发现 commit 不匹配立即失败。普通 wheel 无法独立证明源 commit 时明确标记 `unverified`，不会把期望 SHA 冒充实际 SHA；这种离线安装须另保存 wheel 构建源 checkout 与传输校验记录。

## 排行榜

先保存页面 HTML，再提取 `publicData`，不使用 `initialData`：

```bash
python -m scripts.dais2.export_leaderboard --html source.html --output leaderboard
```

页面只为 DER 提供 Low/Medium/High 分档。其他指标没有对应分档时 CSV 留空，不把整体值复制到分档。`sca_count_inference.csv` 是 SCA 步长兼容的分母集合，不是独立核实的条数。

## 下载与转换

先通过 `HfApi.auth_check` 确认获批账号可访问数据，不能访问就停止，不索要 token。使用官方 `dataset pull --authenticated --revision <40位SHA>` 保存 `selection.jsonl`、`dataset-receipt.json` 和两路源音频；同时保存源 parquet。下载与上传的并发、带宽需要限制；上传后逐文件核对大小或 MD5，才能清理本机临时原始副本。

在已有远程节点的独立目录运行，限制线程、使用低 CPU/IO 优先级，不修改训练环境：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c 3 python -m scripts.dais2.prepare_testsets --source /data/public-all --output /data/prepared --blob-prefix az://internal/container/dais2/REV/prepared
```

- `manifests/public-LANG.jsonl`：`id`、`audio_path`、`text` 兼容现有 VibeVoice 读入，另含语言、版本、重叠分档、人数、时长与校验值。
- `manifests-local/public-LANG.jsonl`：同一内容但指向转换节点的绝对本地路径，MOSS 和 VibeVoice 都可直接读取，不假定 MOSS 的官方 audio loader 支持 `az://`。换节点后必须重新定位本地路径，不能直接使用旧节点路径。
- `audio/ID.wav`：直接调用官方 `build_mono_mix`，16 kHz PCM16，补零后相加而非平均，必要时峰值归一化。
- `references/LANG/official.jsonl`：官方 `reference_from_clip` 的参考，文本优先 `transcript`，否则使用 aligned words；人数统计保留原始 alignment segments。
- `reference.rttm` 与 `reference.uem`：词级活动按同说话人间隔不大于 0.20 s 合并，覆盖完整评估时长。
- `speaker_words.seglst.json` 与 `speaker_words.jsonl`：词级起止时间、说话人和文本，供 `_protocol`/MeetEval 使用；与 transcript 文本来源分开保留。
- `statistics.csv`、`audio.sha256`、`prepare-receipt.json`：各语言统计与转换 provenance。

转换先验证恰好 21 种语言、仅 public、v1/v2 和重叠标签一致，再调用官方 `verify_clip_assets` 校验所有源音频的 SHA256、时长、格式与路径边界，全部通过才创建输出目录并串行混音。receipt 记录源校验的文件数、字节数，以及官方 `mono_mix_manifest()` 返回的 numpy、soundfile、librosa、soxr 和 libsndfile 版本；实际环境快照应与 receipt 一起保存。`--blob-prefix` 只接受无凭据的内部 `az://` 路径，拒绝 query、fragment、userinfo、百分号编码及空白，错误信息不回显输入。输出目录必须为空，避免混合 revision；异常不丢弃样本，失败后应保留日志并使用新的输出目录重跑。

## RTTM 离线打分

```bash
python -m scripts.dais2.score_rttm --reference-jsonl prepared/references/en/official.jsonl --reference-rttm prepared/references/en/reference.rttm --hypothesis-jsonl hypothesis.jsonl --hypothesis-rttm hypothesis.rttm --output scores.json
python -m scripts.dais2.validate_synthetic --output synthetic-validation
```

假设 sidecar 每条必须含 `id` 及明确的 `status: "ok"` 或 `status: "failed"`。成功请求的文本优先提供 `text_segments: [{"speaker": "1", "text": "..."}]`，以保留官方逐段 model cleaner 的边界；也接受 `text_by_speaker`，此时每个说话人的整段文字作为单个 segment 清理，无法恢复原始分段边界。RTTM 无法表达文本，因此不能只凭 RTTM 得到 cpWER。显式失败不能携带预测活动或文本，按官方空预测规则保留在分母：DER/JER 100%、SCA 0、MAE 等于参考人数，符合人数条件的 cp 文本错误率 100%；返回结果保留失败状态。成功空输出必须显式声明 `status: "ok"`。参考与假设 JSONL 必须 ID 集合完全一致，缺失请求仍拒绝，不能静默补成成功或失败。

DER 调用官方 `score_sample`（collar 0 与 0.25 s，均含重叠），文本调用其公开 `score_speakers`，不伪造词时间。zh/ja/ko/th 使用 cpCER，vi 使用 cpSER，其他语言 cpWER；参考不足两个非空说话人时保留官方不可用语义。输出率值为 fraction，DER 分子分母为毫秒说话人时长；跨语言先累加分子分母，不取语言宏平均，也不混合不同文本单位。SCA 的 1 表示 100%。

如果参考 JSONL 包含 `forced_segments`，会按 speaker/start/end 与 RTTM 检查一致性（时间容差 1e-8 s），不允许两套互相矛盾的参考悄悄进入打分。

`validate_prepared` 的参考自评仅允许绝对值 1e-12 的 rate 浮点误差，使用 rel_tol=0；RTTM 秒数序列化和时间边界加法可能产生约 1e-15 的 DER。原始官方得分保持不变，容差写入 validation receipt，超过容差或非有限值立即失败。

参考不足两个非空文本说话人时，官方不计算该条 cp 文本得分。全量自评逐条核实这种资格限制，将 ID 与原因写入 official_cp_unavailable，不伪造为 0 或丢弃该会话的 DER/SCA；其他缺失文本或时间指标仍立即失败。

合成参考两人各 2 s、重叠 1 s；扰动假设分别缩短 0.2 s。官方和 `md_eval_22(regions="all")` 的 c0 DER 都是 10%，c25 都是 0%。`regions="nooverlap"` 排除了错误所在的重叠区，c0 变为 0%；它不是官方口径。已有 `_protocol` 默认 c25/nooverlap 不能直接与官方 c0/all 比较。

后续错误率对比统一写收益 `1 − B/A`，并明确 A/B 的模型、split、口径和文本单位。

## 测试

```bash
PYTHONPATH=. python -m pytest tests/special_standalone/test_dais2_on_cpu.py -q
ruff check scripts/dais2 tests/special_standalone/test_dais2_on_cpu.py
```

测试只使用合成参考和零音频，不需要 HF 权限、真实数据或 GPU。
