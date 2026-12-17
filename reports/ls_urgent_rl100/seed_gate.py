"""研究线：seed@0评测链路门禁，不满足即在首次更新之前终止。"""

import math

SEED_CLEAN = {"ls_test_clean_original": 0.011717, "ls_test_other_original": 0.025189}


def verify_seed(metrics, tolerance):
    if not 0 < tolerance <= 0.005:
        raise ValueError("seed对齐容差必须不超过0.5%相对差异")
    observations = {}
    for source, expected in SEED_CLEAN.items():
        actual = metrics["val-core/" + source + "/p_err/mean@1"]
        if not math.isfinite(actual) or actual < 0:
            raise ValueError("seed的WER无效：" + source)
        discrepancy = abs(actual / expected - 1)
        observations[source] = {"expected": expected, "actual": actual, "relative_discrepancy": discrepancy}
        if discrepancy > tolerance:
            raise ValueError("seed@0与第1步clean不一致，禁止训练：" + source)
    return observations
