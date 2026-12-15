import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib import font_manager
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


def formula_value(sheet, coordinate):
    value = sheet[coordinate.replace('$', '')].value
    if not isinstance(value, str) or not value.startswith('='):
        return value
    average = re.fullmatch(r'=AVERAGE\(([A-Z]+)(\d+):([A-Z]+)(\d+)\)', value)
    if average:
        first_column, first_row, last_column, last_row = average.groups()
        assert first_row == last_row
        values = [formula_value(sheet, cell.coordinate)
                  for row in sheet[first_column + first_row:last_column + last_row] for cell in row]
        assert all(isinstance(item, (int, float)) for item in values)
        return sum(values) / len(values)
    ratio = re.fullmatch(r'=1-([A-Z]+\$?\d+)/\$?([A-Z]+)\$?(\d+)', value)
    if ratio:
        numerator, denominator_column, denominator_row = ratio.groups()
        denominator = formula_value(sheet, denominator_column + denominator_row)
        assert denominator > 0
        return 1 - formula_value(sheet, numerator) / denominator
    raise ValueError('未支持的公式，禁止把缓存空值当结果：' + value)


def assert_result(result):
    for prefix in ('baseline', 'candidate'):
        counts = result[prefix + '_counts']
        assert counts['n_err'] == counts['n_del'] + counts['n_sub'] + counts['n_ins']
        assert counts['n_ref'] > 0
        assert math.isclose(result[prefix + '_wer'], counts['n_err'] / counts['n_ref'], rel_tol=1e-12)
    assert math.isclose(result['relative_gain'], 1 - result['candidate_wer'] / result['baseline_wer'],
                        rel_tol=1e-10, abs_tol=1e-12)


def render_table(headers, rows, path, title, percent_columns, gain_columns, summary_rows=()):
    figure, axis = plt.subplots(figsize=(13, max(2.5, 1.6 + .40 * len(rows))))
    axis.axis('off')
    display = [[format(value * 100, '+.6f' if column in gain_columns else '.6f') + '%'
                if column in percent_columns and isinstance(value, (int, float)) else str(value)
                for column, value in enumerate(row)] for row in rows]
    table = axis.table(cellText=display, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for column in range(len(headers)):
        table[0, column].set_facecolor('#d9e2f3')
    for row_index, row in enumerate(rows, 1):
        for column, value in enumerate(row):
            if row_index - 1 in summary_rows:
                table[row_index, column].set_facecolor('#e2efda')
            if column in gain_columns and isinstance(value, (int, float)):
                table[row_index, column].get_text().set_color('#008000' if value > 0 else '#c00000' if value < 0 else 'black')
    axis.set_title(title, fontsize=11, pad=20)
    figure.tight_layout()
    figure.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--font', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    comparison = json.loads(arguments.comparison.read_text())
    metadata = json.loads(arguments.metadata.read_text())
    assert comparison['complete'] and len(comparison['datasets']) == 12
    arguments.output.mkdir(exist_ok=True, parents=True)
    font_manager.fontManager.addfont(str(arguments.font))
    plt.rcParams.update({'font.family': ['DejaVu Sans', font_manager.FontProperties(fname=arguments.font).get_name()],
                         'axes.unicode_minus': False})
    builder_path = Path('.github/skills/openasr-report/scripts/build_openasr_xlsx.py')
    spec = importlib.util.spec_from_file_location('openasr_builder', builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    labels = [comparison['baseline_label'] + '-E7', comparison['candidate_label'] + '-E7']
    metrics = [{source: values['e7'][prefix + '_wer'] for source, values in comparison['datasets'].items()}
               for prefix in ('baseline', 'candidate')]
    for values in comparison['datasets'].values():
        for scorer in ('e7', 'current'):
            assert_result(values[scorer])
    results = {label: builder.canonical_mapping({source: comparison[prefix].rstrip('/') + '/' + source + '/' +
                                                comparison[prefix + '_file']
                                                for source in comparison['datasets']})
               for label, prefix in zip(labels, ('baseline', 'candidate'), strict=True)}
    assert set(metadata) == set(labels), ('模型metadata必须精确匹配两列', labels)
    for label in labels:
        assert metadata[label].get('model_path') and metadata[label].get('ray_job_id')
    workbook_path = arguments.output / 'comparison.xlsx'
    builder.build_workbook(list(zip(labels, map(builder.canonical_mapping, metrics), strict=True)),
                           workbook_path, model_info=metadata, dataset_results=results)
    workbook = load_workbook(workbook_path)
    sheet = workbook.create_sheet('openlong_comparison')
    sheet.append(['Experiment / checkpoint', 'Earnings21 WER', 'Earnings22 WER', 'CORAAL pooled WER',
                  'Average WER', 'WERR vs C300'])
    for row_index, (label, values) in enumerate(zip(labels, metrics, strict=True), 2):
        sheet.append([label, *[values[source] for source in ('earnings21', 'earnings22', 'coraal')],
                      '=AVERAGE(B' + str(row_index) + ':D' + str(row_index) + ')',
                      '=1-E' + str(row_index) + '/$E$2'])
    for scorer in ('e7', 'current'):
        detail = workbook.create_sheet(scorer + '_dsi_ci')
        detail.append(['集合', 'C WER', 'H WER', 'H对C收益', 'CI下界', 'CI上界',
                       'C D', 'H D', 'C S', 'H S', 'C I', 'H I', '参考词数', '录音数'])
        for source, values in comparison['datasets'].items():
            result = values[scorer]
            detail.append([source, result['baseline_wer'], result['candidate_wer'], result['relative_gain'],
                           *result['relative_gain_ci95'],
                           *[result[prefix + '_counts'][key] for key in ('n_del', 'n_sub', 'n_ins')
                             for prefix in ('baseline', 'candidate')],
                           result['baseline_counts']['n_ref'], result['parents']])
    for current in workbook:
        current.freeze_panes = 'B2'
        for cell in current[1]:
            if current.title != 'openasr':
                cell.fill = PatternFill('solid', fgColor='D9E2F3')
                cell.font = Font(bold=True)
        for row in current:
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
        if current.title in ('openlong_comparison', 'e7_dsi_ci', 'current_dsi_ci'):
            for column in ('B', 'C', 'D', 'E', 'F'):
                for cell in current[column][1:]:
                    cell.number_format = '0.000000%'
            current.column_dimensions['A'].width = 38
            for column in ('B', 'C', 'D', 'E', 'F'):
                current.column_dimensions[column].width = 24
    workbook.save(workbook_path)
    workbook.close()
    workbook = load_workbook(workbook_path, data_only=False)
    sheet = workbook['openlong_comparison']
    long_rows = [[formula_value(sheet, cell.coordinate) for cell in row] for row in list(sheet)[1:]]
    mean = comparison['equal_weight_means']['openlong_3']['e7']
    assert math.isclose(long_rows[0][4], mean['baseline_wer'], rel_tol=1e-12)
    assert math.isclose(long_rows[1][4], mean['candidate_wer'], rel_tol=1e-12)
    assert math.isclose(long_rows[1][5], mean['relative_gain'], rel_tol=1e-10, abs_tol=1e-12)
    source_sheet = workbook['openasr']
    short_rows = [[formula_value(source_sheet, cell.coordinate) for cell in source_sheet[row_index]]
                  for row_index in range(builder.OPENASR_START, builder.OPENASR_AVG + 1)]
    assert all(len(row) == 4 and all(value is not None for value in row) for row in short_rows)
    for source in ('ami_clean', 'gigaspeech_clean', 'spgispeech_clean'):
        assert any(row[0] == source for row in short_rows)
    for index, prefix in enumerate(('baseline', 'candidate'), 1):
        assert math.isclose(short_rows[-1][index], comparison['equal_weight_means']['english_9']['e7'][prefix + '_wer'], rel_tol=1e-12)
    evidence = {'comparison': str(arguments.comparison), 'workbook': str(workbook_path), 'main_scorer': comparison['main_scorer'],
                'baseline': labels[0], 'candidate': labels[1], 'openlong': long_rows, 'english_9': short_rows,
                'verified_from_reopened_workbook': True,
                'note_zh': 'E7/H0主表；CORAAL使用pooled；ML/Ext未测留空；current双边计数在独立sheet；公式从输入格求值，不读空缓存。'}
    (arguments.output / 'table-render-values.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    render_table([cell.value for cell in sheet[1]], long_rows, arguments.output / 'openlong-table.png',
                 'OpenLong：同E7 / H0；CORAAL pooled；baseline=C300', set(range(1, 6)), {5})
    render_table(['集合', labels[0], labels[1], 'H对C收益'], short_rows,
                 arguments.output / 'english-table.png', '英文九短：同E7 / H0；baseline=C300；均值为等权',
                 {1, 2, 3}, {3}, (9,))
    workbook.close()
    print(json.dumps({'verified': True, 'output': str(arguments.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
