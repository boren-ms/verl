# 第二轮交叉验证

本目录基于`b7d756af79980fb8d7969a1ac0ba2324005e6fe3`，复用上一轮方案A的素材、统计匹配、reference正规化逆和解码配置。

`preregister.json`在首次GPU解码前固定了四SNR网格、单late探针、三折、拟合目标、平局规则和8 GPU h墙钟预算。`run.py init`生成固定fold，`render`仅改变全局或family SNR与late_gain，不按WER挑素材；`decode`校验SHA和正式冻结参数。`analyze.py calibrate`只在训练折拟合旋钮并输出OOF，随后在全量拟合并冻结；`report`汇总真实三seed及非商业item141参考。

OOF是未见折逐句错误数的线性插值估计，不等价于新旋钮真实渲染解码；late0.7只实测−1.5dB一个切片，其余SNR使用加性误差数近似，负数截0。正式三seed使用全量拟合参数，故偏乐观；不能用它替代OOF结论。

运行位置为远程CPU池，`nice -n 19`，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`，同时最多两个渲染worker；专用GPU池只负责真实ASR解码，必须在预算内恢复Paused且0pods。运行目录`/tmp/urgent24_commercial/r2`与上一轮隔离；归档前缀为`az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/r2/`。

最终中文报告同步到`/tmp/urgent24_commercial_r2.md`，原始逐句结果和resource_accounting均归档。收益统一为1 − B/A，A为官方noisy相同句子三次corpus WER均值。

编排脚本有意绑定本轮临时目录、Azure前缀和submission ID。已有GPU账本时禁止重置预算或直接重跑；新实验必须先换新目录、前缀和ID，并取得新的资源预算。

## 第二轮实测结论

2026-12-16 17:18:57 PST已核验专用pool为Paused且0pods。8次各1000条真实解码均成功，GPU墙钟保守上界6.316801/8 GPU h，Ray作业合计5.125738 GPU h，两者不相加；剩余预算不足以完整执行方案B，因此B未运行。

最终`freeze.json`为TUT −1.321229、DEMAND −1.590909、WHAM +1.5 dB，late_gain=1.0。正式seed0/1/2的WER为8.92424%/8.78404%/8.99434%，对应A=9.04467%，收益1 − B/A为+1.331%/+2.882%/+0.556%；seed1超过overall的2%门槛，三版完整验收未通过。该配置仅用于复现，不是达标配置。

合并OOF插值估计WER为9.17147%，对应A=9.04467%，收益1 − B/A为−1.402%，overall在2%参考线内；但三折收益为−15.424%/+8.910%/+1.797%，折间不稳，多处分组偏差较大。OOF只有插值预测，不应冒称新旋钮实测；全量正式结果由全量拟合，偏乐观，且不得用seed平均掩盖seed1失败。

远程CPU回归112 passed、0 skipped；格式、mypy及其余适用hooks通过。4个全库既有失败项`check-docs-time-info`、`check-license`、`validate-structure`、`check-naming-conventions`已单独保留原始失败日志并在定向提交中跳过，没有修改无关文件。
