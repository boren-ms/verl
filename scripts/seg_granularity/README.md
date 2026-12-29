# 段粒度第 0 阶段：研究线

## 下一步：只读停顿诊断

`pause_diagnosis.py` 只读取既有 M0 r1，提取与 `FA-CORRECTION` 一致的 hypothesis 段内/首尾 FA 区间，计算相对会话噪声底和参考语音中位数的帧能量，以及官方 `silero-vad==6.2.0` 自带 JIT 的神经语音概率。完整预注册分类、oracle、时长档和判定门槛见 [PAUSE_PROTOCOL.md](PAUSE_PROTOCOL.md)，不按结果调参。

私有 `ROOT` 沿用下述 staging，但停顿诊断只需 `dais/scores/M0/r1` 和 `david/scores/M0/r1`。另将第 0 阶段的 `input-manifest.json`、冻结 runtime identity 和原始 M0 r1 的 A/U-VAD summaries 放入 `ROOT/frozen/{input-manifest.json,runtime-identity.json,output/...}`；`output` 下保留原始 `DATASET/M0/r1/LANGUAGE/VARIANT/summary.json` 层级。md-eval-22 的 SHA 必须与冻结 runtime 一致。DAIS-2 的既有 `speaker_words.jsonl` 作为额外绑定 SHA 的词边界 sidecar；DavidAI 原始 `reference_words` 没有词时间，显式标不可用，不插值伪造。

使用 `uv` 在自有 `/tmp` 目录管理 Python 3.12 环境，依赖 NumPy/SciPy/SoundFile、CPU 可用的 Torch/Torchaudio、MeetEval 0.4.3 和 `silero-vad==6.2.0`。若官方模型在节点不可获得，则只用能量并记录 fallback，不另找模型下载渠道。不修改训练环境或 checkout。运行前核查 `bls` 和节点 CPU/load；只借用闲置 CPU，nice19、单线程、并发≤2（默认1），停顿诊断没有 GPU 例外。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
nice -n19 .venv/bin/python scripts/seg_granularity/pause_diagnosis.py ROOT --code-head CODE_COMMIT
nice -n19 .venv/bin/python scripts/seg_granularity/pause_report.py ROOT DESTINATION
nice -n19 .venv/bin/python -m unittest discover -s scripts/seg_granularity -p 'test_*.py' -v
```

`--limit N --benchmark-dataset DAIS-2` 或 `DavidAI` 将基准输出隔离在独立目录，不混入主统计；正式运行默认覆盖全部1458会话。`--shard-count 2 --shard-index 0/1` 仅在已有放置许可且总并发≤2时使用。每条缓存绑定输入、源码、依赖、模型、词时间 sidecar 及原始 A/U-VAD summary 身份，不匹配直接拒绝。报告器要求全部21语言、1458会话及评分复现通过才给完整判定；产出中文 Markdown、逐语言/时长档 CSV、会话级 paired bootstrap 10000次 CI、逐区间能量/概率与人工抽查材料。原始音频和完整参考/假设不提交仓库。

只读已有 M0 / PX 输出，不重新解码、不训练。`run.py` 调用固定 E0 `postproc.py`，`core.py` 仅处理 activity 时间区间；逻辑 transcript sidecar 独立于 RTTM 并逐字节保持不变，不生成新的 ASR 内容或说话人标签。

## 在看结果之前固定的实现口径

- 主评分：DAIS-2 调用固定官方 toolkit 的 `diarization_error_rate`（collar 0、含重叠）；DavidAI 调用 MeetEval 0.4.3 的 `md_eval_22`（collar 0、regions all）。原始参考与评测时长不变。
- U-oracle：hypothesis 与参考全局 activity 相交；全局无语音 gap ≥0.2 s 切开，首尾收紧。完全位于参考静音的 activity 可以为空，但原始 transcript sidecar 不删文字；这是不可部署的时间轨上限，不是新的解码输出。
- U-VAD：原 E0 P1，α=0.3、25 ms 能量窗、10 ms hop、静音 ≥0.2 s 切开并收紧首尾。无 voiced frame 保留原段。
- U-align：原 E0 MMS_FA；固定 uroman 1.3.1.1 + 小写 + 非 `[a-z' ]` 字符转空格，词间 gap ≥0.2 s 切开，每侧补 0.2 s（不超出原段，相邻片段补边相遇时在 gap 中点相接）。不在测试集调参。
- uroman 覆盖门槛：原文每个 Unicode letter 都必须能被 uroman 转为至少一个可用拉丁字符；任一 letter 无法覆盖、空归一化、对齐失败或任一词的时间区间缺失/非法，整段保留原始 activity。按语言报告尝试数、成功数和时长覆盖率，不剔除失败条目。
- DAIS-2 en 另跑 `U-align-E0`，保留原 E0 英文 text_units / word_tokens，其他参数相同，报告与 uroman 版本的差值，不以结果反向改归一化。
- transcript 和 activity 是两个显式 sidecar：cpWER / 官方 cp 仅使用原始逻辑 transcript，不以重新切开的时间碎片重新规范化 ASR 文本；不声称 tcpWER 不变。每个源先重算 cp 并复现已有基线，再以 SHA-256 守卫所有 timing-only 变体的文本评分输入完全一致。
- 官方 cp 的适用范围不扩大：官方 toolkit 对少于两个非空 reference speaker 的条目不提供 cp。仅当既有 `unavailable.cp_text` 明确记录这一原因、且重新核对 speaker 数量符合规则时，标记 `official_included=false`；仍独立计算 supplemental cp 分子/分母和输入 SHA 供逐变体硬守卫，官方聚合不计该条。没有明确原因或不符合规则的缺项报错，不用 `None == None` 代替验证。
- 缓存必须匹配 runtime 和输入指纹：非测试 Python 源码、固定 toolkit/plugin/E0、包版本、MMS_FA 权重、md-eval、参考/假设/原文/会话顺序与音频内容 SHA-256 均绑定。变更任一项后旧 summary 或 alignment cache 不复用；每次运行保存 `identities/*.json`。
- FA 拆分按 hypothesis 的段边界：先在每个 hypothesis 段内找参考全局语音的第一次与最后一次相交，二者之间参考无语音的 FA 为段内停顿；其余参考无语音的 FA 为贴段首尾（完全没有参考语音相交的段也归此类）；参考有语音时多报说话人为其他。同 speaker 的重叠 hypothesis 按 speaker 并集计数，有任一活动段将该时刻夹在参考语音之间时归段内，避免重复计时；不同 hypothesis 段不跨段连接。三项精确加总为 scorer 的 FA。旧版按 original_reference 粗段边界的拆分仅作 reference proxy 诊断，不再替代本项主统计。
- U-align 的最终片段合法性在 fallback 的保护范围内检查，校验通过后才增加成功数和成功时长；越界、乱序或空活动保留原段并继续后续段。
- r1/r2 在同一物理会话上合并成 paired cluster，再按会话有放回抽样 10000 次，随机种子 20261218。报告 A、B、收益 `1 − B/A` 的 percentile 95% CI；DAIS-2 同时报整体和逐语言，不把 2 次重复当作独立会话。

## 预先规定的判定

- 继续模型侧：两集上同一个部署型变体 U-align 或 U-VAD 相对 M0 的 DER 收益都 ≥15%，收益 CI 不含 0，且 miss 增加 ≤1 pp。
- 不做模型侧：U-oracle 收益 <10%，或两个部署型变体都因 miss 增加抵消到 <5%。
- 其余：待定。缺少任一必需变体、评分复现或 cp 不变检查失败时，不作完整判定。

## 运行

FA 定义使用 `FA_definition=hypothesis-boundaries-v1`，新 summary 的 `implementation_version=20261218-v3`，summary 与每条 record 都携带定义标记；汇总器拒绝旧 v2、缺失标记或混合定义，避免把旧 reference proxy 数值挂上 hypothesis 标签。冻结 v2 输出必须保留旧身份，不能只补标记冒充重算；历史报告的 CPU 派生修正另存原输入与结果 SHA、新代码 head 及口径，不回写旧 summary。

输入 staging 在 `ROOT/dais/{prepared,scores}`、`ROOT/david/scores/M0/{r1,r2}`；固定 toolkit 放 `ROOT/runtime/src`，固定 E0 源码放 `ROOT/runtime/postproc.py`，既有 `vibevoice_asr` 与 HF normalizer 源码放 `ROOT/runtime/plugins`，DavidAI 既有 PX/HF 评分和音频也在 runtime。输入目录是私有 staging，不提交音频、参考转录、hypothesis 全文、token 或 SAS。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n19 .venv/bin/python seg_granularity/test_core.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n19 .venv/bin/python seg_granularity/run.py ROOT --variants A,U-oracle,U-VAD
```

`--align-cache PATH` 是缓存目录，不是单一文件；每个分片应使用自己的目录。`--shard-index INDEX --shard-count COUNT` 按固定 group 顺序分片，不改变评分口径。

CPU 单线程、nice 19，并发 ≤2，不改变训练资源，不开新 pool。MMS_FA 的 CPU 实测外推超过半天后，主人另行批准临时 resume 已暂停的独占 `longform-e4-n1-critical`（1×8 H100）；resume 前检查无 pod，完成 editable install 和 import 检查后，GPU 对齐可用 8 个单线程 worker、一卡一个。从 resume 起 35 分钟硬截止，按 8 卡墙钟计费，总量 <5 GPU·h；先测速度，若外推跑不完则停止并报告，不自行延长。对齐结束确认无本任务 job 和 GPU compute process 后立即 pause，不占卡写报告。
