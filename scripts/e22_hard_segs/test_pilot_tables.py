import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook

from scripts.e22_hard_segs.pilot_tables import assert_result, formula_value, main


class PilotTableTests(unittest.TestCase):
    def test_formula_resolution_uses_ratio_of_means(self):
        sheet = Workbook().active
        sheet.append(['C', .1, .2, .3, '=AVERAGE(B1:D1)', '=1-E1/$E$1'])
        sheet.append(['H', .05, .2, .3, '=AVERAGE(B2:D2)', '=1-E2/$E$1'])
        self.assertAlmostEqual(formula_value(sheet, 'F2'), 1 - (.05 + .2 + .3) / (.1 + .2 + .3))
        self.assertEqual(formula_value(sheet, 'F1'), 0)
        sheet['G1'] = '=SUM(B1:D1)'
        with self.assertRaises(ValueError):
            formula_value(sheet, 'G1')

    def test_dsi_and_gain_are_verified(self):
        counts = {'n_ref': 100, 'n_err': 10, 'n_del': 2, 'n_sub': 5, 'n_ins': 3}
        result = {'baseline_counts': counts, 'candidate_counts': dict(counts),
                  'baseline_wer': .1, 'candidate_wer': .1, 'relative_gain': 0}
        assert_result(result)
        result['candidate_counts']['n_del'] = 3
        with self.assertRaises(AssertionError):
            assert_result(result)

    def test_completed_workbook_and_rendering_are_consistent(self):
        sources = ('earnings21', 'earnings22', 'coraal', 'ami_clean',
                   'earnings22-cleaned-aa-chunked', 'gigaspeech_clean', 'ls_clean', 'ls_other',
                   'monsoon_en_in', 'spgispeech_clean', 'voxpopuli-cleaned-aa', 'urgent2024')
        baseline = {'n_ref': 100, 'n_err': 10, 'n_del': 2, 'n_sub': 5, 'n_ins': 3}
        candidate = {'n_ref': 100, 'n_err': 9, 'n_del': 2, 'n_sub': 4, 'n_ins': 3}
        result = {'baseline_counts': baseline, 'candidate_counts': candidate, 'baseline_wer': .1,
                  'candidate_wer': .09, 'relative_gain': .1, 'relative_gain_ci95': [.05, .15], 'parents': 1}
        comparison = {'complete': True, 'datasets': {source: {'e7': result, 'current': result} for source in sources},
                      'baseline_label': 'C300-H0', 'candidate_label': 'H300-H0', 'main_scorer': {'revision': 'synthetic'},
                      'baseline': 'az://synthetic/C', 'candidate': 'az://synthetic/H',
                      'baseline_file': '0.jsonl', 'candidate_file': '0.jsonl',
                      'equal_weight_means': {group: {'e7': result} for group in ('openlong_3', 'english_9')}}
        metadata = {label: {'model_path': 'synthetic', 'ray_job_id': label}
                    for label in ('C300-H0-E7', 'H300-H0-E7')}
        font = Path('/tmp/e22-DroidSansFallbackFull.ttf')
        if not font.exists():
            self.skipTest('集成绘图需要远程报告字体')
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'comparison.json').write_text(json.dumps(comparison))
            (work / 'metadata.json').write_text(json.dumps(metadata))
            arguments = ['pilot_tables', '--comparison', str(work / 'comparison.json'),
                         '--metadata', str(work / 'metadata.json'), '--font', str(font), '--output', str(work / 'tables')]
            with patch('sys.argv', arguments):
                main()
            values = json.loads((work / 'tables/table-render-values.json').read_text())
            self.assertTrue(values['verified_from_reopened_workbook'])
            self.assertAlmostEqual(values['openlong'][1][5], .1)
            self.assertEqual(len(values['english_9']), 10)


if __name__ == '__main__':
    unittest.main()
