import hashlib
import importlib.metadata
import inspect
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf
import kaldialign

from recipe.phimm.reward import asr_eval, asr_response
from scripts.e22_hard_segs.analyze import distribution, rows
from scripts.e22_hard_segs.bridge_audit import PRESERVE, detail, word_categories
from scripts.e22_hard_segs.bridge_run import ROOT

WORK = Path('/root/e22-pilot-filtered')
DESTINATION = 'az://orngwus2cresco/data/boren/data/Training/e22_hard_segs_20261215_filtered_v1/'
GENERATIONS = 'az://orngwus2cresco/data/boren/outputs/v2611_eval/e22_hard_segs_20261215_{}/val_data_gen/e22_hard/0.jsonl'
SOURCES = {'apptek': 'apptek_quartr', 'voxpopuli': 'voxpopuli', 'quartr': 'apptek_quartr'}
GAP = '<e22-filter-gap>'


def alignment_audit(reference, hypothesis):
    reference_words = PRESERVE(reference).split()
    hypothesis_words = PRESERVE(hypothesis).split()
    if not reference_words or GAP in reference_words or GAP in hypothesis_words:
        raise ValueError('空参考或对齐标记冲突')
    categories = word_categories(hypothesis_words)
    inserted = []
    counts = Counter()
    hypothesis_position = 0
    operations = Counter()
    for reference_word, hypothesis_word in kaldialign.align(reference_words, hypothesis_words, GAP):
        if reference_word == GAP:
            category = categories.get(hypothesis_position, 'other_unverified')
            counts[category] += 1
            operations['n_ins'] += 1
            inserted.append({'word': hypothesis_word, 'category': category, 'position': hypothesis_position,
                             'context': ' '.join(hypothesis_words[max(0, hypothesis_position - 4):hypothesis_position + 5])})
        elif hypothesis_word == GAP:
            operations['n_del'] += 1
        elif reference_word != hypothesis_word:
            operations['n_sub'] += 1
        if hypothesis_word != GAP:
            hypothesis_position += 1
    expected = kaldialign.edit_distance(reference_words, hypothesis_words)
    assert operations['n_ins'] == expected['ins']
    assert sum(operations.values()) == expected['total']
    return {'n_ref': len(reference_words), **{key: operations[key] for key in ('n_ins', 'n_del', 'n_sub')},
            'insertions_per_100_reference_words': 100 * operations['n_ins'] / len(reference_words),
            'inserted_categories': dict(counts), 'inserted_words': inserted}


def scorer_provenance():
    modules = (asr_eval, asr_response, inspect.getmodule(PRESERVE.__class__))
    return {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'source_sha256': {str(Path(module.__file__).resolve()): hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                              for module in modules},
            'packages': {package: importlib.metadata.version(package) for package in ('kaldialign', 'transformers', 'numpy')}}


def main():
    WORK.mkdir(exist_ok=True)
    candidates = {}
    source_ids = defaultdict(set)
    input_hashes = {}
    for source, directory in SOURCES.items():
        uri = ROOT + directory + '/' + source + '_selected.jsonl'
        with bf.BlobFile(uri, 'rb') as stream:
            raw = stream.read()
        input_hashes[uri] = hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            candidate = json.loads(line)
            assert candidate['id'] not in candidates
            candidates[candidate['id']] = candidate
            source_ids[source].add(candidate['id'])
    assert {source: len(identities) for source, identities in source_ids.items()} == {'apptek': 1299, 'voxpopuli': 1610, 'quartr': 691}
    groups = defaultdict(list)
    for split in ('aq', 'vox'):
        for output in rows(GENERATIONS.format(split)):
            if output['segment_id'] in candidates:
                groups[output['segment_id']].append(output)
        print('已读取 rollout', split, sum(map(len, groups.values())), flush=True)
    audit_rows = []
    selected = defaultdict(list)
    for segment_id, candidate in sorted(candidates.items()):
        outputs = groups[segment_id]
        assert len(outputs) == len({output['uid'] for output in outputs}) == 16
        ranked = []
        for output in outputs:
            info = detail(output)
            assert info['reward_model']['ground_truth'] == candidate['text']
            hypothesis = asr_response.get_hyp_text(info['segment_outputs'], version=2609)
            result = asr_eval.measure_openasr_en_wer(hypothesis, candidate['text'])
            ranked.append((result['wer'], str(output['uid']), hypothesis))
        wer, uid, hypothesis = sorted(ranked)[7]
        mean = sum(item[0] for item in ranked) / len(ranked)
        deviations = [(item[0] - mean) ** 2 for item in ranked]
        dominant = max(deviations) / sum(deviations) > .75 if sum(deviations) else False
        audit = alignment_audit(candidate['text'], hypothesis)
        keep = audit['insertions_per_100_reference_words'] < 2
        audit_rows.append({'id': segment_id, 'source': candidate['source'], 'duration': candidate['audio_length'],
                           'median_uid': uid, 'median_current_wer': wer, 'reference': candidate['text'],
                           'hypothesis': hypothesis, 'keep': keep,
                           'single_rollout_dominant_variance': dominant, **audit})
        if keep:
            selected[candidate['source']].append(candidate)
    summary = {'method_zh': '已有V2S3A 16 rollout按当前WER/uid取下中位；保留填充词的全局Levenshtein插入率严格<2/100参考词',
               'input_sha256': input_hashes, 'scorer': scorer_provenance(), 'sources': {}}
    for source in SOURCES:
        source_rows = [row for row in audit_rows if row['source'] == source]
        rejected = [row for row in source_rows if not row['keep']]
        categories = Counter()
        category_segments = Counter()
        for row in rejected:
            categories.update(row['inserted_categories'])
            category_segments.update(row['inserted_categories'].keys())
        path = WORK / (source + '_filtered.jsonl')
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected[source]))
        summary['sources'][source] = {
            'before_segments': len(source_rows), 'before_hours': sum(row['duration'] for row in source_rows) / 3600,
            'after_segments': len(selected[source]), 'after_hours': sum(row['audio_length'] for row in selected[source]) / 3600,
            'rejected_segments': len(rejected), 'rejected_insertion_categories_words': dict(categories),
            'single_rollout_dominant_before': sum(row['single_rollout_dominant_variance'] for row in source_rows),
            'single_rollout_dominant_after': sum(row['single_rollout_dominant_variance'] for row in source_rows if row['keep']),
            'rejected_insertion_categories_segments': dict(category_segments),
            'insertion_rate_before': distribution([row['insertions_per_100_reference_words'] for row in source_rows]),
            'insertion_rate_after': distribution([row['insertions_per_100_reference_words'] for row in source_rows if row['keep']]),
            'manifest': DESTINATION + path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    retained = sum(map(len, selected.values()))
    exposure = min(7680, 3 * retained)
    summary['mixture'] = {'retained_segments': retained, 'target_exposures': exposure,
                          'total_training_exposures': 38400, 'hard_fraction': exposure / 38400,
                          'mean_repeats': exposure / retained if retained else 0}
    prior = WORK / 'filter-summary.json'
    if prior.exists():
        previous = json.loads(prior.read_text())
        assert previous['input_sha256'] == summary['input_sha256']
        assert all(previous['sources'][source]['sha256'] == summary['sources'][source]['sha256'] for source in SOURCES)
    (WORK / 'filter-audit.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in audit_rows))
    (WORK / 'filter-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    for path in WORK.glob('*'):
        if path.is_file():
            bf.copy(str(path), DESTINATION + path.name, overwrite=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
