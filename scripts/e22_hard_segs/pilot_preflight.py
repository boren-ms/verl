import copy
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf
import datasets
import hydra
import yaml
from omegaconf import OmegaConf, open_dict

import recipe.phimm.main_asr_remax
from recipe.phimm.agentic.dataset import ASRDataset
from scripts.e22_hard_segs.filter_selected import DESTINATION
from verl.audio_source import audio_spec_source, parse_audio_spec

WORK = Path('/root/e22-pilot-preflight')
OUTPUT = 'az://orngwus2cresco/data/boren/outputs/e22_hard_segs/stage2_filtered_pilot_20261215/preflight/'
NAMES = ('apptek', 'voxpopuli', 'quartr')


def audio_paths(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [path for item in value for path in audio_paths(item)]
    if isinstance(value, (str, dict)):
        spec = parse_audio_spec(value)
        return [audio_spec_source(spec) if spec is not None else value]
    raise TypeError(type(value))


def row_audio_paths(row):
    source = row.get('audio_path') or row.get('audio_file') or row.get('audio_chunk')
    paths = audio_paths(source)
    assert paths, '训练行缺少音频身份'
    return paths


def hard_source(name):
    return {'dataset_name': 'jsonl', 'jsonl_paths': DESTINATION + name + '_filtered.jsonl',
            'add_task_info': {'style': 'display', 'language': 'English', 'lang_hint': True},
            'post_process': {'add_field': {'fields': {'data_source': 'e22_hard_' + name}},
                             'verl_format': {'prompt_key': 'prompt',
                                             'extra_keys': ['id', 'source', 'session_id', 'audio_length', 'locale']}}}


def anonymize_run(value, name):
    if isinstance(value, dict):
        return {key: anonymize_run(child, name) for key, child in value.items()}
    if isinstance(value, list):
        return [anonymize_run(child, name) for child in value]
    if isinstance(value, str):
        return value.replace(name, '<pilot-run>')
    return value


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    datasets.disable_progress_bars()
    with hydra.initialize_config_dir(config_dir=str(Path(__file__).resolve().parent), version_base=None):
        control = hydra.compose(config_name='pilot_base')
    treatment = copy.deepcopy(control)
    with bf.BlobFile(DESTINATION + 'pilot_mix/treatment-mix.yaml', 'r') as stream:
        mixture = yaml.safe_load(stream)
    with open_dict(treatment):
        treatment.trainer.experiment_name = 'e22_pilot_h_20261215'
        treatment.data.train_data.extend([hard_source(name) for name in NAMES])
        treatment.data.mix = mixture
        for name in NAMES:
            treatment.reward_map['e22_hard_' + name] = 'train_librispeech'
    sources = {}
    hashes = {}
    with bf.BlobFile(DESTINATION + 'filter-summary.json', 'r') as stream:
        frozen_summary = json.load(stream)
    for name in NAMES:
        with bf.BlobFile(DESTINATION + name + '_filtered.jsonl', 'rb') as stream:
            raw = stream.read()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        assert hashes[name] == frozen_summary['sources'][name]['sha256']
        sources[name] = [json.loads(line) for line in raw.splitlines()]
    hard_ids = {row['id']: name for name, population in sources.items() for row in population}
    assert len(hard_ids) == 1467
    print('开始加载C真实训练混合', flush=True)
    control_data = ASRDataset(control.data.train_files, None, control.data)
    print('C加载完成，开始加载H真实训练混合', len(control_data), flush=True)
    treatment_data = ASRDataset(treatment.data.train_files, None, treatment.data)
    print('H加载完成，开始核验曝光与音频身份', len(treatment_data), flush=True)
    assert len(control_data) == len(treatment_data) == 293048
    original_audio = set()
    original_ids = set()
    for batch in control_data.ds.iter(batch_size=1024):
        audio_columns = {key: value for key, value in batch.items()
                         if key in ('audio_path', 'audio_file', 'audio_chunk')}
        for index in range(len(batch['data_source'])):
            original_audio.update(row_audio_paths({key: value[index] for key, value in audio_columns.items()}))
        for info in batch.get('extra_info', []):
            if info and info.get('id'):
                original_ids.add(info['id'])
    overlaps = {}
    for name, population in sources.items():
        exact = [row['id'] for row in population
                 if set(row_audio_paths(row)) & original_audio]
        identifiers = [row['id'] for row in population if row['id'] in original_ids]
        overlaps[name] = {'selected': len(population), 'exact_audio_uri_overlap': len(exact),
                          'exact_id_overlap': len(identifiers), 'audio_overlap_ids': exact,
                          'id_overlap_ids': identifiers}
    exposures = Counter()
    observed = Counter()
    for batch in treatment_data.ds.select(range(38400)).iter(batch_size=1024):
        for source, info in zip(batch['data_source'], batch['extra_info'], strict=True):
            observed[source] += 1
            if source.startswith('e22_hard_'):
                assert info['id'] in hard_ids
                exposures[info['id']] += 1
    assert sum(exposures.values()) <= 3 * len(hard_ids)
    assert sum(exposures.values()) == 4372
    configs = {}
    for name, config in (('c', control), ('h', treatment)):
        container = OmegaConf.to_container(config, resolve=True)
        configs[name] = container
        path = WORK / ('pilot_' + name + '.yaml')
        path.write_text(OmegaConf.to_yaml(OmegaConf.create(container)))
    comparable_control = anonymize_run(configs['c'], 'e22_pilot_c_20261215')
    comparable_treatment = anonymize_run(configs['h'], 'e22_pilot_h_20261215')
    for config in (comparable_control, comparable_treatment):
        config['data'].pop('train_data')
        config['data'].pop('mix')
        for key in ('experiment_name', 'default_local_dir', 'default_hdfs_dir', 'validation_data_dir'):
            config['trainer'].pop(key, None)
        for name in NAMES:
            config['reward_map'].pop('e22_hard_' + name, None)
    assert comparable_control == comparable_treatment, 'C/H 除混合和实验身份外有未批准差异'
    actual_sources = defaultdict(int)
    for identity, count in exposures.items():
        actual_sources[hard_ids[identity]] += count
    report = {'manifest_sha256': hashes, 'epoch_rows': len(control_data), 'steps': 300, 'batch': 128,
              'hard_selected': len(hard_ids), 'hard_exposures': sum(exposures.values()),
              'hard_fraction': sum(exposures.values()) / 38400,
              'hard_mean_exposures_all_selected': sum(exposures.values()) / len(hard_ids),
              'source_exposures': dict(actual_sources), 'all_source_exposures': dict(observed),
              'unique_hard_seen': len(exposures), 'max_hard_exposures': max(exposures.values()),
              'production_overlap': overlaps, 'config_only_mix_and_identity_diff': True,
              'original_audio_identities': len(original_audio),
              'overlap_limitation_zh': '精确URI/ID只覆盖同身份重用，不能识别重新封装或重编码的同音频；不据此宣称跨版本零重复。',
              'hard_style': 'display', 'reward': 'V4A train_librispeech identity，未改奖励公式',
              'config_sha256': {name: hashlib.sha256((WORK / ('pilot_' + name + '.yaml')).read_bytes()).hexdigest()
                                for name in ('c', 'h')},
              'environment_roots': {key: os.environ.get(key) for key in
                                    ('DATA_PATH', 'USER_HOME_PATH', 'USER_DATA_PATH', 'USER_OUTPUT_PATH')}}
    path = WORK / 'preflight.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for artifact in WORK.iterdir():
        if artifact.is_file():
            bf.copy(str(artifact), OUTPUT + artifact.name, overwrite=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
