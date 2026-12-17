# DAIS-2 推理与打分准备

更新时间：2026-12-17 07:25 PST（America/Los_Angeles）。本目录只包含代码，不包含 gated 音频、参考转录、真实会话 ID 或凭据。

## 固定版本与资源门禁

- 开发 base：`fb13aa6fa92444c60124512cff78e1e43920d466`，分支 `exp/dais2-diar-inference`。
- 数据 revision：`b04d0ef63a803388e4233d8cc0decd71f569563f`，public 全部 21 语言、1413 条、63.6320746 h。
- 推理及 P1 runtime：PR #17 的 `91fa39406da9305ce3ce59525f01d2d1fed4b185`；官方适配器：PR #18 的 `3064c46beb5b4431eb0cf4719947f45ab8f3d198`。分别准备独立、tracked clean 的 checkout，不能直接使用尚未包含修复的 main。
- 官方 toolkit：`8b142ae2115a8f70785efc42d492034170a578f5`（2.2.0），正式评分由官方适配器校验实际 checkout。
- `prepare.py` 仅生成计划，不申请资源、不执行模型。计划中的 `gpu_allocation_confirmed` 和 `model_provenance_verified` 初始均为 false，不是运行授权。
- 必须先收到 ExpManager 明确分配的 pool，才能核实资源、准备模型和进行 GPU smoke；预告的释放时间不代表已分配。
- 共 509.0566 audio-hours 的等效推理任务。先测实际吞吐与最长样本，计入 linking、加载和冗余；预计超过 192 GPU-hours 时先询问 ExpManager，不能自行扩容。

## 模型与重复定义

| 系统 | 推理配置 | 两次的区别 |
| --- | --- | --- |
| M0 | MOSS vLLM，整录音单个 m1 window，无记忆、无 linking | greedy seed 固定 0；shard seed 为 1/2 |
| PX | MOSS vLLM，M3b 90 s prefix-window；M2-on-M3b CAM++ AHC/cannot-link，threshold 0.4 | 同上，不称为独立随机 seed |
| R-win | PX 的流程，checkpoint 换为 p3v3-rwin-20261211-r3-s343 | 同上 |
| B0 | VibeVoice HF，mean acoustic frontend，FA2/bf16、batch 1、greedy、官方 24 kHz loader、loop-recovery 开、不启用 loop-progress-reset | seed 0/1 |

B0 为 `microsoft/VibeVoice-ASR` revision `d0c9efdb8d614685062c04425d91e01b6f37d944`，不是随机前端的 B0-paper。MOSS base 对应内部 `moss-10304d92`；模型文件 SHA256、vLLM/HF 环境、GPU image 尚须在分配节点验证。M0 的整段 vLLM context/profile 容量也必须经过最长样本 smoke，不能默默换成窗口版。

## CPU 计划与正式评分

使用 `uv` 管理独立环境。官方 toolkit 依赖用其固定 checkout 的 lockfile；另需 `requirements-score.txt` 中的 CPU 评分兼容版本。不要修改训练环境，不需要安装 torch 来跑 energy-VAD P1。

```bash
python -m scripts.dais2_inference.prepare --manifests /internal/prepared/manifests --audio-root /node/prepared/audio --model-root /node/models --output /internal/plan --remote-output /node/runs
python -m scripts.dais2_inference.score --prepared /node/prepared --details /node/runs/B0/r1/w0/decode/details.jsonl /node/runs/B0/r1/w1/decode/details.jsonl --runtime-root /node/runtime --scoring-root /node/scoring --qwen-eval-dir /node/qwen2_audio_eval --output /node/scores/B0/r1
```

第二条只是示意，必须传入该系统该次全部 shard 文件，缺任何 ID 都会拒绝。默认仅准备评分；添加 `--execute` 才会执行 CPU 评分，不会运行模型。`--verify-audio` 可在计划阶段校验全部混合音频 SHA256；真正启动前必须在目标节点执行一次。

每个系统每次生成 8 个时长平衡 shard，总计 64 个 decode task。先把 shard manifests 放到计划指定的目标路径，再按分配资源执行 argv；`post_decode_commands` 中 MOSS linking 需要 GPU，不属于 CPU dry-run。不要把 shell glob 自行展开成多个参数；既有 convert/linker 接收单个 glob 字符串。B0 的 shard details 可以直接共同传入 scorer，MOSS 则先完成统一转换。

scorer 严格检查每个 manifest ID 恰有一条结果，不会静默丢掉失败请求；明确失败或不可恢复解析失败保留为 failed。官方 failed 请求记 DER/JER 100%、SCA 0，其他指标遵从固定官方适配器。raw 与 P1 分开生成官方 JSONL/RTTM 和 `_protocol` details。所有评分 subprocess 关闭 CUDA、nice 19、ionice idle、CPU 单线程。

## 汇总、收益与名次

```bash
python -m scripts.dais2_inference.summarize --runs /internal/eight-runs.json --manifests /internal/prepared/manifests --leaderboard /internal/public_diarization.csv --output /internal/comparison.csv
```

`eight-runs.json` 为八项列表，每项提供 `system`（M0/PX/R-win/B0）、`repeat`（1/2）、`scoring_root`。必须八组齐全。输出采用 long CSV，所有比例为 fraction（展示百分比时乘 100），MAE 是人数。每次结果和两次均值都保留，overall DER 累加说话人时长分子分母；不做语言宏平均。官方 cpWER/cpCER/cpSER 分开聚合，不能混用单位。DER 按 low/medium/high 另列。

两次结果要求参考条数完全一致；参考时长比较只容忍浮点累加尾差（`rel_tol=1e-12`、`abs_tol=1e-9`），仍拒绝实质时长或条数变化。该容差只作用于汇总 gate，不改变已保存的推理结果、评分结果或分子分母。

收益固定为 `1 − B/A`；MOSS 各组 A=B0，R-win 另外 A=PX。同语言、同口径、同 variant、同重复或同均值配对；A=0 或缺失时留空。SCA 本身不是错误率，不对 SCA 直接计算该收益。

只对 raw 官方、同语言、同重叠分档、同指标排名：公开系统与本地两次均值共同参加，重复单次不重复占名次，ties 用 competition rank。不将 `_protocol`、P1、官方 c25 强行排进原始 c0 榜单。公开 CSV 没有 overall 行，不能据此伪造排行榜 overall DER；缺失或不支持语言保留为空，当前不输出可能误导的平均名次。

## 必须保留的口径差异

- 官方 DER：c0 含重叠，另报 c25 含重叠；`_protocol` 主口径为 c25/nooverlap，另外三种 DER 设置也保留。
- 官方参考活动来自 aligned words（gap ≤ 0.20 s 合并），文本优先 transcript；`_protocol` 参考文本来自词级对齐。二者可有合法文本差异。
- 官方 zh/ja/ko/th 为 cpCER、vi 为 cpSER，其他语言 cpWER；`_protocol` 字符级集合是 zh/ja/th，不包括 ko。
- P1 使用固定 energy VAD（min_sil 0.3、alpha 0.3、pad 0）；固定代码的文本分割只有 zh 按字符，其他语言按空白词，不能冒称针对 ja/ko/th 做了额外适配。
- public 只有 DER 有重叠分档；cp/SCA/MAE 缺失分档留空。单说话人参考的官方 cp unavailable 保留，不当成 0。

## 已完成验证

`tests/special_standalone/test_dais2_inference_on_cpu.py` 包含纯合成规划、覆盖、P1 路径、非零多语言加权、收益和排名测试。额外 21 语言 CPU 端到端 dry-run 使用 4 s 静音和交替双说话人，不涉及模型或真实数据推理；raw/P1 官方 DER/JER/cp 为 0、SCA 100%，所有 `_protocol` DER 为 0。合成 transcript 与 aligned words 有意不同，故 `_protocol` 文本错误不为 0，不应误报为模型性能。
