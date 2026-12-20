# b2_2nd33 长音频 rmL 准备（研究线）

更新时间：2026-12-19 PST。这里只准备数据与配置，未获得正式训练授权；2 步真实 dry-run 等待分配 pool。

## 固定来源

- 基于 `b863ebc9bf2b4c4100b6a4f32d5dcef4affcb924`，分支 `exp/b2-2nd33-lf-rml`。
- 只使用 b2_2nd33 org 8214 行、33 场会，不引入 rmL 的其他数据；相邻行按 manifest 原顺序组成 60–90 s 父，到 60 s 停止，超过 90 s 拒绝此起点后重抽，不截断、不添静音，text 原文空格连接。
- 合法候选 8089，seed20261219 无放回采样父 5476，全部 org 8214 行为 K1，父:K1=40:60，共 13690 行；父之间允许源行重叠，不能理解为全局不重复曝光。
- 切分为 rs6 `152a26f3c` 的生产 `random_split`，K10、even_jitter、jitter0.2、seed42；preflight 核对运行代码 AST 和 `verl/audio_source.py` 与该 pin 相同。
- K1 反事实实现依赖 PR #50 的 `87ddceb92948fd9f6e1cdcccdb56fce6cfc336e9`，这里只移植 5 个必要文件，不另行提出 K1 修复。

## 数据准备

只在有原始音频读取权限的远程节点运行，`nice 19`、`ionice -c 3`，隐藏 CUDA，四个线程变量均为1。不得复制认证文件或 key；权限失败就停下报告。

```bash
nice -n 19 ionice -c 3 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python plugins/phimm/scripts/prepare_b2_2nd33_lf_rml.py --output /root/b2-rml-data --pinned-source /root/pinned-rs6 --publish
```

`--pinned-source` 目录应从 `152a26f3c` 提取 `plugins/phimm/src/recipe/phimm/data/dataset.py` 为 `dataset.py`、`verl/audio_source.py` 为 `audio_source.py`，不提取其他数据。发布 manifest 与 receipt 已完成；不要覆盖 immutable 路径重跑，复核时另选 output 且不加 `--publish`。

## 必须运行配置门禁

recipe 继承原 `remax_2611s3a_b2_2nd33_lf_only`，并显式恢复 offload、vLLM32/mode0、val_batch256；仍必须使用 preflight 生成的完整 CLI overrides 删除继承的新 env/scorer 等配置，禁止只用裸 recipe 启动。

```bash
python plugins/phimm/scripts/preflight_b2_2nd33_lf_rml.py --baseline /path/to/d8ktlsry-remote-config-preflight.json --output /path/to/evidence/batch48
python plugins/phimm/scripts/preflight_b2_2nd33_lf_rml.py --baseline /path/to/d8ktlsry-remote-config-preflight.json --output /path/to/evidence/batch128 --batch-size 128
```

baseline 必须为 d8ktlsry 已审计 `remote-config-preflight.json`，SHA256 `a4025bb34b8d5ba0f556909bbe8c073da1d2a1c3cd91a245d7186e6199eb22f5`。脚本只生成 JSON、不执行训练。必须在分配的目标 pod 上重跑并核对完整 resolved config，`hydra.searchpath` 使用该 checkout 的真实路径，不能直接使用本机快照里的绝对路径。

保留 lr2.4e-6、n8、ppo_mini_batch128 段行、ppo_epochs1、total_epochs8，TN 与 fdb17836a 相同。正式候选256 controller steps，验证/保存100、200、256；末步验证需要 `val_at_end=true`，这是相对 d8 的显式差异。奖励α0/β1/timeout660，`apply_to_single_segment=true` 为显式处理因素，K1 的真实 greedy rescore 不是旧 sentinel0。

## 两方案与 dry-run 门禁

- 48 行：按 224/4.6 最近8倍数取值；期望220.8段，固定mix实际前256步均值221.25段，总542 optimizer updates。
- 128 行：期望588.8段，固定mix实际均值591.18359375段，总1320 optimizer updates；106步/epoch，需要3次遍历，不改变total_epochs8。
- `audit_b2_2nd33_lf_rml_batches.py` 在远程以生产 `mix_datasets` 核对顺序，update计数含128段倍数padding，不将n8再重复算成8倍update。
- dry-run overrides 只使用 `[console]`，2步、禁验证/保存、禁末步验证，独立实验名；与正式配置的全部差异有单独JSON。恢复日志W&B仅用于正式获批之后，沿用 `https://msaip.wandb.io`、`genai/v2611`，不寻找或复制凭据。
- 真实2步必须捕获K1/K10的TQ段级 `segcf_d`、`rm_scores`、`reward_baselines`、response_mask，逐有效token核对生产ReMax advantage=d_i；分别报告非零比例、完整session数、0超时与步时。109项CPU单测不能替代这项真实验收。
- 不使用 `remax-segcf-a1` 或原LF pool做GPU工作，不新建/恢复pool，不动他人pool/EUR；等协调者分配，未分配不启动。

## 评测与批准

冻结E7为 `bbd5f52d382db91b521a79b665b41bbcfa49efed`，复用 seed 的 frozen scorer manifest、compare.py、440录音及2000次配对bootstrap（seed0、CORAAL八subset分层）；训练内输出与merged HF独立终评分开。

报告位于 `asr-exp-results/reports/2026-12/b2-2nd33-lf-rml-prep-20261219/`。预算全为待真实dry-run校准的情景，不是实测承诺；五项启动前检查未全部通过，不能因准备PR存在而开训。人工逐行审阅待办，AI辅助编写；不合并、不正式训练。
