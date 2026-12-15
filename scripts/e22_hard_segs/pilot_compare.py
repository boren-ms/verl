import argparse
import datetime
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.e22_hard_segs.bridge_audit import ENGLISH, LONG, corpus_counts, loaded
from scripts.e22_hard_segs.dual_bridge import paired_result
from scripts.e22_hard_segs.filter_selected import scorer_provenance
from scripts.e22_hard_segs.frozen_scorer import provenance


def region_indices(keys, mapping, identity_pairs):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        legacy_key = identity_pairs[key]
        groups[mapping[legacy_key]['un_defined_region']].append(index)
    assert sum(map(len, groups.values())) == len(keys)
    return dict(groups)


def subset_counts(counts, indices):
    parents = [counts['rescored_parent_counts'][index] for index in indices]
    total = Counter()
    for parent in parents:
        total.update(parent)
    return {'rescored_parent_counts': parents,
            'rescored_parent_errors': [parent['n_err'] for parent in parents],
            'rescored_parent_references': [parent['n_ref'] for parent in parents],
            'rescored_dsi': dict(total), 'rescored_wer': total['n_err'] / total['n_ref']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--baseline-label', default='C')
    parser.add_argument('--candidate-label', default='H')
    parser.add_argument('--baseline-file', default='0.jsonl')
    parser.add_argument('--candidate-file', default='0.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--openlong-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--company-mapping', type=Path)
    parser.add_argument('--earnings22-identity-pairs', type=Path)
    arguments = parser.parse_args()
    if bool(arguments.company_mapping) != bool(arguments.earnings22_identity_pairs):
        parser.error('公司地区分析必须同时提供官方metadata映射和step0身份映射')
    assert 1 <= arguments.workers <= 4
    arguments.output.mkdir(exist_ok=True, parents=True)
    sources = LONG if arguments.openlong_only else LONG + ENGLISH
    started = time.monotonic()
    report = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'baseline': arguments.baseline, 'candidate': arguments.candidate,
              'baseline_label': arguments.baseline_label, 'candidate_label': arguments.candidate_label,
              'baseline_file': arguments.baseline_file, 'candidate_file': arguments.candidate_file,
              'main_scorer': provenance(), 'online_scorer': scorer_provenance(),
              'datasets': {}, 'n_boot': 2000, 'seed': 0,
              'note_zh': '同一scorer、严格同参考键逐录音配对；收益1−B/A，主口径E7，online附表；上下文须由调用方记录。'}
    samples = {scorer: {} for scorer in ('e7', 'current')}
    generators = {scorer: np.random.default_rng(0) for scorer in samples}
    for source in sources:
        first = loaded(arguments.baseline.rstrip('/') + '/' + source + '/' + arguments.baseline_file)
        second = loaded(arguments.candidate.rstrip('/') + '/' + source + '/' + arguments.candidate_file)
        assert set(first) == set(second), (source, len(first), len(second))
        keys = sorted(first)
        first = {key: first[key] for key in keys}
        second = {key: second[key] for key in keys}
        result = {}
        for scorer in samples:
            baseline = corpus_counts(first, workers=arguments.workers, scorer=scorer, keep_parent_counts=True)
            candidate = corpus_counts(second, workers=arguments.workers, scorer=scorer, keep_parent_counts=True)
            result[scorer] = paired_result(baseline, candidate, seed=generators[scorer], keep_samples=True)
            if source == 'earnings22' and arguments.company_mapping:
                metadata = json.loads(arguments.company_mapping.read_text())
                identities = json.loads(arguments.earnings22_identity_pairs.read_text())
                groups = region_indices(keys, metadata['mapping'], identities)
                report.setdefault('company_regions', {})[scorer] = {
                    'semantics_zh': '仅为公司所在地区，不代表说话人口音或母语；探索性切片CI未校正多重比较。',
                    'metadata_sha256': metadata['metadata_sha256'],
                    'regions': {region: paired_result(subset_counts(baseline, indices),
                                                      subset_counts(candidate, indices), seed=0)
                                for region, indices in sorted(groups.items())}}
            samples[scorer][source] = result[scorer].pop('bootstrap_samples')
            rows = [{'reference_key': key, 'baseline': baseline['rescored_parent_counts'][index],
                     'candidate': candidate['rescored_parent_counts'][index]} for index, key in enumerate(keys)]
            (arguments.output / (source + '-' + scorer + '-parents.jsonl')).write_text(
                ''.join(json.dumps(row) + '\n' for row in rows))
        report['datasets'][source] = result
        report['elapsed_seconds'] = time.monotonic() - started
        (arguments.output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({'source': source, **result}, ensure_ascii=False), flush=True)
    report['equal_weight_means'] = {}
    for group, population in (('openlong_3', LONG), ('english_9', ENGLISH)):
        if not set(population).issubset(sources):
            continue
        report['equal_weight_means'][group] = {}
        for scorer in samples:
            first = np.mean([report['datasets'][source][scorer]['baseline_wer'] for source in population])
            second = np.mean([report['datasets'][source][scorer]['candidate_wer'] for source in population])
            baseline_samples = np.mean([samples[scorer][source][0] for source in population], axis=0)
            candidate_samples = np.mean([samples[scorer][source][1] for source in population], axis=0)
            report['equal_weight_means'][group][scorer] = {
                'baseline_wer': float(first), 'candidate_wer': float(second),
                'relative_gain': float(1 - second / first),
                'relative_gain_ci95': np.quantile(1 - candidate_samples / baseline_samples, [.025, .975]).tolist()}
    report['complete'] = set(report['datasets']) == set(sources)
    report['elapsed_seconds'] = time.monotonic() - started
    (arguments.output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({'complete': report['complete'], 'equal_weight_means': report['equal_weight_means']},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
