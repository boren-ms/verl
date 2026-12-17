# 第二轮交叉验证

本目录基于`b7d756af79980fb8d7969a1ac0ba2324005e6fe3`，复用上一轮方案A的素材、统计匹配、reference正规化逆和解码配置。

`preregister.json`在首次GPU解码前固定了四SNR网格、单late探针、三折、拟合目标、平局规则和8 GPU h墙钟预算。`run.py init`生成固定fold，`render`仅改变全局或family SNR与late_gain，不按WER挑素材；`decode`校验SHA和正式冻结参数。`analyze.py calibrate`只在训练折拟合旋钮并输出OOF，随后在全量拟合并冻结；`report`汇总真实三seed及非商业item141参考。

OOF是未见折逐句错误数的线性插值估计，不等价于新旋钮真实渲染解码；late0.7只实测−1.5dB一个切片，其余SNR使用加性误差数近似，负数截0。正式三seed使用全量拟合参数，故偏乐观；不能用它替代OOF结论。

运行位置为远程CPU池，`nice -n 19`，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`，同时最多两个渲染worker；专用GPU池只负责真实ASR解码，必须在预算内恢复Paused且0pods。运行目录`/tmp/urgent24_commercial/r2`与上一轮隔离；归档前缀为`az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/r2/`。

最终中文报告同步到`/tmp/urgent24_commercial_r2.md`，原始逐句结果和resource_accounting均归档。收益统一为1 − B/A，A为官方noisy相同句子三次corpus WER均值。
