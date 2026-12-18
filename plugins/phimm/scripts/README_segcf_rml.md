# 研究线：rmL-rs10 / rmL-rs20

训练 base 为 `ce0a0a550fcd6bd162ae3d8d950ace0caf20c737`，切法继承 rs6 `152a26f3ce25318e1f241e14c51e5bcd9f566ddd` 的 `even_jitter`。

`prepare_segcf_rml.py` 仅在远程空闲 CPU 上以 `nice -n 19` 和单线程运行；按来源从 org 随机拼到 60–90 s，父内 org 不重复，跨父可重复，不加静音、不截断，merge seed 为 20261218 加各来源 loader seed。

K10/K20 共用同一批父 manifest；loader 在生成任务提示之前按 seed42、±20% 抖动切音频。参考始终保留整父文本，奖励按整链打分，不把参考切给各段。五来源配额和其余 K1 来源与 rs6 相同。

FL 短父例外遵循已批准的来源规则：“FL 的原始录音很短，凑不到60 s就尽量拼长”。脚本先尝试恢复合法60–90 s组合，仅确实无法达到60 s时允许FL短父并单独报告；非FL一律报错。父内org仍不重复，因此仅有三条各2 s时允许返回6 s。此次已发布数据的FL父也全部达到60–90 s，没有实际使用该例外；该事实不代表今后任意输入都保证达到60 s，K10的整体<3 s门槛始终有效。

对齐版父 batch 为 K10=80、K20=44，b128 对照为128；所有组段级 `ppo_mini_batch_size=128`、micro perGPU4、n8、恒定 lr2.4e-6、1367 controller steps。K20 的44已获准不要求8整除，必须先 dry-run 验证；运行时不能切分才退回48并报告。N0 关闭 segment_cf；N2 使用 alpha0、beta1，K1仍按 legacy ReMax。

K10 的 <3 s 段须≤5%；K20没有段长门槛。正式训练前核查数据、训练链数值回归和 GPU dry-run。两池短 pilot 合计不得超过10 GPU h；八组正式训练均已获准，按对齐K10、对齐K20、b128K10、b128K20顺序排队。按实测步时投影，任一组超过900 GPU h或八组合计超过4300 GPU h须先报告，但不用中途停。

判定口径：三集均值 WER 收益≥+1.1%且配对 bootstrap 95% CI不含0判有效；≤−1.1%且CI不含0判变差；其他待定。按录音配对、corpus分层bootstrap2000次，沿用bbd5f52d3旧评分。rs6 CI半宽仅作评测抽样噪声代理，不包含训练seed噪声；功效不足单列为研究风险。

完整预检、文件差异与运行证据发布到结果仓库 `longform-asr/runs/segcf-20261214/runs-rml/`。脚本与YAML由AI辅助生成，PR合并前仍须人类提交者逐行审核并运行相关测试；agent review不能代替人类审核。
