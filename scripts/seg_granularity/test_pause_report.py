"""停顿汇总的预注册判定、按时长权重与会话配对测试。"""

import copy
import unittest

from pause_report import bootstrap, decision, distribution_rows, uvad_summary


def comparison(share, gain, lower=1):
    return dict(interior_silence_share=share, gain=gain, CI=dict(gain=[lower, gain + 1]))


def record(reference, false_alarm, silent, voiced):
    baseline = dict(reference=reference, miss=1, FA=false_alarm, conf=1)
    oracle = dict(baseline, FA=false_alarm - silent)
    return dict(
        A=baseline,
        B=oracle,
        other_FA_s=0,
        intervals=[
            dict(category="interior", label="silence", duration_s=silent, duration_bin="1-2"),
            dict(category="interior", label="voiced", duration_s=voiced, duration_bin="1-2"),
        ],
    )


class PauseDecisionTest(unittest.TestCase):
    def test_exact_continue_threshold_and_positive_ci(self):
        self.assertEqual(decision({"DAIS-2": comparison(60, 25), "DavidAI": comparison(60, 25)}), "模型侧值得做")

    def test_zero_in_ci_prevents_continue(self):
        self.assertEqual(decision({"DAIS-2": comparison(60, 25, 0), "DavidAI": comparison(60, 25)}), "待定")

    def test_both_low_silence_close(self):
        self.assertEqual(decision({"DAIS-2": comparison(29.99, 40), "DavidAI": comparison(29.99, 40)}), "收尾")

    def test_both_low_gain_close(self):
        self.assertEqual(decision({"DAIS-2": comparison(40, 9.99), "DavidAI": comparison(40, 9.99)}), "收尾")

    def test_one_dataset_failure_is_inconclusive(self):
        self.assertEqual(decision({"DAIS-2": comparison(25, 9), "DavidAI": comparison(70, 30)}), "待定")

    def test_missing_dataset_rejected(self):
        with self.assertRaises(ValueError):
            decision({"DAIS-2": comparison(70, 30)})


class PauseReportTest(unittest.TestCase):
    def test_weighted_by_duration_not_interval_count(self):
        rows = distribution_rows([record(100, 10, 1, 9)], "DAIS-2", "all")
        silent = next(
            row
            for row in rows
            if row["category"] == "interior" and row["duration_bin"] == "all" and row["label"] == "silence"
        )
        self.assertEqual(silent["category_share"], 10)
        self.assertEqual(silent["pp"], 1)

    def test_paired_bootstrap_and_determinism(self):
        records = [record(100, 10, 2, 8), record(200, 20, 4, 16)]
        original = copy.deepcopy(records)
        actual = bootstrap(records)
        self.assertEqual(actual, bootstrap(records))
        self.assertEqual(records, original)
        self.assertAlmostEqual(actual["A"]["DER"], 100 * 34 / 300)
        self.assertAlmostEqual(actual["B"]["DER"], 100 * 28 / 300)
        self.assertAlmostEqual(actual["gain"], 100 * (1 - 28 / 34))
        self.assertAlmostEqual(actual["interior_silence_share"], 20)
        self.assertEqual(actual["CI"]["miss_delta_pp"], [0, 0])

    def test_uvad_uses_remaining_duration(self):
        value = uvad_summary(
            [dict(U_VAD_missed=dict(remaining_s=10, silence_remaining_s=1, uncut_s=4, silence_uncut_s=2))]
        )
        self.assertEqual(value["remaining_silence_share"], 10)
        self.assertEqual(value["uncut_silence_share"], 50)


if __name__ == "__main__":
    unittest.main()
