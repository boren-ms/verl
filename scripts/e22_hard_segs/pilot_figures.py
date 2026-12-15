import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import blobfile as bf
import fitz
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


def load_json(path):
    with bf.BlobFile(str(path), 'r') as stream:
        return json.load(stream)


def shared_rows(first, second, key, limit):
    for population in (first, second):
        steps = [row['step'] for row in population]
        assert len(steps) == len(set(steps)), '存在重复step，须先核验原始日志，禁止静默覆盖'
    first_values = {row['step']: row[key] for row in first if row['step'] <= limit and key in row}
    second_values = {row['step']: row[key] for row in second if row['step'] <= limit and key in row}
    return [(step, first_values[step], second_values[step])
            for step in sorted(first_values.keys() & second_values.keys())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--c-metrics', required=True)
    parser.add_argument('--h-metrics', required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--font', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluation-tables', type=Path)
    arguments = parser.parse_args()
    arguments.output.mkdir(exist_ok=True, parents=True)
    font_manager.fontManager.addfont(str(arguments.font))
    plt.rcParams.update({'font.family': ['DejaVu Sans', font_manager.FontProperties(fname=arguments.font).get_name()],
                         'axes.unicode_minus': False, 'font.size': 11, 'pdf.fonttype': 42})
    first = load_json(arguments.c_metrics)
    second = load_json(arguments.h_metrics)
    evidence = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'interim': not bool(arguments.evaluation_tables),
                'runs': {'C': {'run': 'e22_pilot_c_20261215', 'wandb_id': 'xnewdea5'},
                         'H': {'run': 'e22_pilot_h_20261215', 'wandb_id': 'mz550rb2'}},
                'source_metrics': {'C': arguments.c_metrics, 'H': arguments.h_metrics},
                'steps_observed': {'C': [row['step'] for row in first], 'H': [row['step'] for row in second]},
                'validation_scorer': 'current upstream，包含ab6d6ee9c；H2；不是E7主表或H0终评',
                'shared_controls': {'steps': 300, 'batch': 128, 'rollout_n': 16, 'seed': 20261215,
                                    'lr': 2.4e-7, 'topology': '1x8', 'lora_rank': 320, 'lora_alpha': 640,
                                    'initial_checkpoint': 'V4A global_step_2289 final HF，MD5 8c57558a803ad8b044643446b995e3ba'},
                'config_differences': [{'key': 'data.train_data / data.mix', 'C': '原V4A来源比例',
                                        'H': '1467段难段，前300步占11.3854167%，其余按原比例缩放',
                                        'evidence': 'pilot-preflight-report.md、preflight/mix-audit.json'}],
                'reward_semantics_zh': 'char/word为1−错误率，word_del/word_ins为1−删除/插入率，越高越好；训练批次混合不同，不能当作验证收益。其余未绘制字段仅保留覆盖与原始值，不猜测方向。',
                'validation': {}, 'reward_coverage': {}, 'reward_shared_window': {},
                'note_handoff_zh': '未提供可用vault，Obsidian交接尚未执行；不擅自创建或修改个人笔记。',
                'pptx_generated': False}
    colors = ('#2369bd', '#d86425')
    pdf_path = arguments.output / 'report.pdf'
    figures = []
    with PdfPages(pdf_path) as document:
        figure, axis = plt.subplots(figsize=(11.69, 8.27))
        axis.axis('off')
        axis.set_title('配置差异：C 对照 / H 难段处理（研究线）', pad=25)
        table = axis.table(cellText=[['data.train_data / data.mix', 'V4A原来源比例',
                                     '难段11.3854167%；原来源按比例缩放']],
                           colLabels=['有效配置', 'C', 'H'], loc='center', cellLoc='center',
                           colWidths=[.34, .24, .42])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 3)
        axis.text(.02, .25, '仅混合是处理因素；新LoRA、重置optimizer、lr、seed、拓扑与步数均相同。\n'
                  '原始配置与逐字段核验见pilot-preflight-report.md；单seed不覆盖跑间方差。',
                  transform=axis.transAxes)
        figure.tight_layout()
        document.savefig(figure)
        plt.close(figure)

        figure, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        for axis, source in zip(axes.flat, ('earnings22', 'earnings21', 'coraal', 'urgent2024'), strict=True):
            key = 'val-core/' + source + '/p_err/mean@1'
            rows = shared_rows(first, second, key, arguments.step)
            evidence['validation'][source] = [{'step': step, 'C': baseline, 'H': candidate,
                                               'relative_gain': 1 - candidate / baseline,
                                               'difference_pp': 100 * (candidate - baseline)}
                                              for step, baseline, candidate in rows]
            for label, column, color in zip(('C', 'H'), (1, 2), colors, strict=True):
                axis.plot([row[0] for row in rows], [100 * row[column] for row in rows],
                          marker='o', label=label, color=color)
            axis.set(title=source + ('（pooled）' if source == 'coraal' else ''),
                     xlabel='optimizer step', ylabel='WER (%)；越低越好')
            axis.legend()
            axis.grid(alpha=.2)
        figure.suptitle('验证：H2 / current online；仅实际共享步，无插值\nE7双评分与DSI/CI另见comparison.json，不与H0混比')
        figure.tight_layout(rect=(0, 0, 1, .92))
        path = arguments.output / 'validation.png'
        figure.savefig(path, dpi=150)
        figures.append(path.name)
        document.savefig(figure)
        plt.close(figure)

        if arguments.evaluation_tables:
            evidence['evaluation_tables'] = json.loads((arguments.evaluation_tables / 'table-render-values.json').read_text())
            assert evidence['evaluation_tables']['verified_from_reopened_workbook']
            for name, title in (('openlong-table.png', '验证终点：OpenLong / E7 / H0；baseline=C300'),
                                ('english-table.png', '验证终点：英文九短 / E7 / H0；baseline=C300')):
                figure, axis = plt.subplots(figsize=(11.69, 8.27))
                axis.imshow(plt.imread(arguments.evaluation_tables / name))
                axis.axis('off')
                axis.set_title(title, fontsize=11, pad=18)
                figure.tight_layout()
                document.savefig(figure)
                plt.close(figure)

        keys = sorted({key for row in first + second for key in row if key.startswith('reward-core/')})
        for key in keys:
            evidence['reward_coverage'][key] = {
                label: sum(key in row and row['step'] <= arguments.step for row in rows)
                for label, rows in (('C', first), ('H', second))}
            rows = shared_rows(first, second, key, arguments.step)
            if rows:
                evidence['reward_shared_window'][key] = {
                    'first_step': rows[0][0], 'last_step': rows[-1][0], 'observations_each': len(rows),
                    'C_mean': float(np.mean([row[1] for row in rows])),
                    'H_mean': float(np.mean([row[2] for row in rows]))}
        figure, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        for axis, component in zip(axes.flat, ('char', 'word', 'word_del', 'word_ins'), strict=True):
            key = 'reward-core/' + component + '/mean'
            rows = shared_rows(first, second, key, arguments.step)
            for label, column, color in zip(('C', 'H'), (1, 2), colors, strict=True):
                axis.plot([row[0] for row in rows], [row[column] for row in rows],
                          label=label + ' (n=' + str(len(rows)) + ')', color=color, alpha=.8, linewidth=.8)
            axis.set(title=key, xlabel='optimizer step', ylabel='accuracy；越高越好')
            axis.legend()
            axis.grid(alpha=.2)
        figure.suptitle('reward-core：原始共享步；混合不同，仅作训练批次诊断\n无平滑、无插值；精确共享窗口均值见reward-window.csv')
        figure.tight_layout(rect=(0, .21, 1, .92))
        table_axis = figure.add_axes((.08, .015, .84, .17))
        table_axis.axis('off')
        table_rows = []
        for component in ('char', 'word', 'word_del', 'word_ins'):
            window = evidence['reward_shared_window']['reward-core/' + component + '/mean']
            table_rows.append([component, str(window['first_step']) + '–' + str(window['last_step']),
                               window['observations_each'], format(window['C_mean'], '.6f'),
                               format(window['H_mean'], '.6f'),
                               format(window['H_mean'] - window['C_mean'], '+.6f')])
        table = table_axis.table(cellText=table_rows, colLabels=['分量', '共享窗口', '每组n', 'C均值', 'H均值', 'H−C'],
                                 loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.15)
        path = arguments.output / 'reward-core.png'
        figure.savefig(path, dpi=150)
        figures.append(path.name)
        document.savefig(figure)
        plt.close(figure)
    with (arguments.output / 'reward-window.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'first_step', 'last_step', 'observations_each', 'C_mean', 'H_mean'])
        for key, values in evidence['reward_shared_window'].items():
            writer.writerow([key, *values.values()])
    evidence['figures'] = figures
    expected_pages = 5 if arguments.evaluation_tables else 3
    with fitz.open(pdf_path) as document:
        assert len(document) == expected_pages
        text = '\n'.join(page.get_text() for page in document)
        assert all(heading in text for heading in ('配置差异', '验证', 'reward-core'))
        renders = []
        for index, page in enumerate(document, 1):
            name = 'page-' + str(index) + '.png'
            page.get_pixmap(matrix=fitz.Matrix(.9, .9)).save(arguments.output / name)
            renders.append(name)
    pages = [Image.open(arguments.output / name).convert('RGB') for name in renders]
    contact = Image.new('RGB', (max(page.width for page in pages), sum(page.height for page in pages)), 'white')
    offset = 0
    for page in pages:
        contact.paste(page, (0, offset))
        offset += page.height
        page.close()
    contact.save(arguments.output / 'contact-sheet.png')
    evidence['pdf'] = {'path': pdf_path.name, 'renderer': 'matplotlib.backends.backend_pdf.PdfPages',
                        'page_count_expected': expected_pages, 'page_count': expected_pages, 'verified': True,
                        'text_extraction': 'PyMuPDF', 'extracted_text_characters': len(text),
                        'page_renders': renders, 'contact_sheet': 'contact-sheet.png',
                        'sha256': hashlib.sha256(pdf_path.read_bytes()).hexdigest()}
    (arguments.output / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps({'output': str(arguments.output), 'figures': figures}, ensure_ascii=False))


if __name__ == '__main__':
    main()
