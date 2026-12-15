import argparse
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import blobfile as bf
import torch
import yaml
from ray.job_submission import JobSubmissionClient
from safetensors import safe_open
from safetensors.torch import save_file


def canonical_tensors(state):
    result = {}
    for key, tensor in state.items():
        assert '.lora_' not in key, ('仍有未合并adapter', key)
        target = key.replace('.base_layer.', '.')
        assert target not in result, ('去除base_layer后键冲突', target)
        assert isinstance(tensor, torch.Tensor)
        result[target] = tensor.detach().clone().contiguous()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=('c', 'h'))
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    run = 'e22_pilot_' + arguments.group + '_20261215'
    client = JobSubmissionClient('http://localhost:8265')
    state = str(client.get_job_status(run)).lower().rsplit('.', 1)[-1]
    assert state == 'succeeded', ('训练尚未成功结束，禁止导出终点', run, state)
    config = yaml.safe_load((Path('/root/e22-pilot-preflight') / ('pilot_' + arguments.group + '.yaml')).read_text())
    assert config['trainer']['total_training_steps'] == 300
    assert config['actor_rollout_ref']['model']['lora_rank'] == 320
    assert config['actor_rollout_ref']['model']['lora_alpha'] == 640
    checkpoint = Path(config['trainer']['default_local_dir']) / 'global_step_300'
    actor = checkpoint / 'actor'
    shards = sorted(actor.glob('model_world_size_*_rank_*.pt'))
    coverage = [re.fullmatch(r'model_world_size_(\d+)_rank_(\d+)\.pt', path.name).groups() for path in shards]
    assert len(coverage) == 8 and {(int(world), int(rank)) for world, rank in coverage} == {(8, rank) for rank in range(8)}
    assert all(path.stat().st_size > 0 for path in shards)
    work = Path('/root/e22-pilot-export') / arguments.group
    work.mkdir(parents=True, exist_ok=True)
    target = work / 'qwen_hf'
    assert not target.exists(), '导出目录已存在，须先核验原有结果，禁止覆盖未知结果'
    target.mkdir()
    converter = Path('plugins/qwen35_audio/src/hf_qwen35_audio/convert_verl_to_pt.py')
    command = [sys.executable, str(converter), '--input', str(checkpoint), '--output', str(work / 'model.pt'),
               '--match-lora-merged', '--lora-alpha', '640', '--lora-rank', '320', '--workers', '2']
    with (work / 'converter.log').open('w') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    converter_log = (work / 'converter.log').read_text()
    merged = re.search(r'Merged (\d+) LoRA adapter pairs', converter_log)
    assert merged and int(merged[1]) > 0, '未核实LoRA合并数'
    tensors = canonical_tensors(torch.load(work / 'model.pt', map_location='cpu', weights_only=True))
    from verl.utils.fs import copy_to_local

    base = Path(copy_to_local(config['actor_rollout_ref']['model']['path']))
    with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as reference:
        assert set(tensors) == set(reference.keys()), '导出tensor键与共同step0不一致'
        for key, tensor in tensors.items():
            assert list(tensor.shape) == reference.get_slice(key).get_shape(), key
            assert tensor.dtype == torch.bfloat16, (key, tensor.dtype)
    save_file(tensors, target / 'model.safetensors', metadata={'format': 'pt'})
    del tensors
    assets = []
    for path in base.iterdir():
        if path.is_file() and path.suffix not in ('.safetensors', '.pt', '.bin') and not path.name.startswith('.'):
            shutil.copyfile(path, target / path.name)
            assets.append(path.name)
    assert {'config.json', 'tokenizer_config.json', 'tokenizer.json', 'preprocessor_config.json'} <= set(assets)
    fingerprints = {}
    for path in sorted(target.iterdir()):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        fingerprints[path.name] = {'bytes': path.stat().st_size, 'sha256': digest}
    destination = config['trainer']['default_hdfs_dir'].rstrip('/') + '/global_step_300/qwen_hf/'
    assert not bf.exists(destination), 'Blob导出目标已存在，须先核验，禁止盲目覆盖'
    for path in sorted(target.iterdir()):
        bf.copy(str(path), destination + path.name, overwrite=False)
        assert bf.stat(destination + path.name).size == path.stat().st_size
    report = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'run': run,
              'checkpoint_step': 300, 'checkpoint': str(checkpoint), 'world_size': 8,
              'shards': [{'name': path.name, 'bytes': path.stat().st_size} for path in shards],
              'base_model': config['actor_rollout_ref']['model']['path'], 'lora_rank': 320, 'lora_alpha': 640,
              'merged_adapter_pairs': int(merged[1]), 'converter_sha256': hashlib.sha256(converter.read_bytes()).hexdigest(),
              'converter_command': command, 'export': destination, 'files': fingerprints,
              'note_zh': '官方转换器默认历史BF16 adapter转换后FP32合并，未启用preserve-lora-precision；与共同step0逐键核验shape，base_layer键冲突与残留adapter均拒绝。Blob上传检查长度，SHA256来自本地文件，不冒称远端再次下载复算。'}
    path = work / 'export-proof.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    bf.copy(str(path), destination + path.name, overwrite=False)
    bf.copy(str(work / 'converter.log'), destination + 'converter.log', overwrite=False)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
