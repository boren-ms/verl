import hashlib
import inspect
import json
from pathlib import Path

import blobfile as bf
import peft
import torch
import yaml
from peft.tuners.lora.layer import Linear

from scripts.e22_hard_segs.pilot_preflight import OUTPUT, WORK


def config_differences(first, second, path=''):
    if first == second:
        return []
    if isinstance(first, dict) and isinstance(second, dict):
        return [difference for key in sorted(set(first) | set(second))
                for difference in config_differences(first.get(key), second.get(key), path + '.' + key)]
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        return [difference for index, (old, new) in enumerate(zip(first, second, strict=True))
                for difference in config_differences(old, new, path + '[' + str(index) + ']')]
    if 'WANDB_API_KEY' in path:
        raise ValueError('配置中出现W&B key字段，拒绝保存')
    return [{'path': path, 'production': first, 'pilot_c': second}]


def main():
    configs = {name: yaml.safe_load((WORK / ('pilot_' + name + '.yaml')).read_text()) for name in ('c', 'h')}
    assertions = {}
    adapters = []
    for name, config in configs.items():
        model = config['actor_rollout_ref']['model']
        actor = config['actor_rollout_ref']['actor']
        assert model['lora_rank'] == 320 and model['lora_alpha'] == 640
        assert model.get('lora_adapter_path') is None
        assert config['trainer']['resume_mode'] == 'disable'
        assert actor['optim']['lr'] == 2.4e-7 and actor['optim']['lr_scheduler_type'] == 'constant'
        assert actor['fsdp_config']['seed'] == config['actor_rollout_ref']['ref']['fsdp_config']['seed'] == 20261215
        torch.manual_seed(actor['fsdp_config']['seed'])
        base = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        inputs = torch.randn(4, 8, dtype=torch.bfloat16)
        before = base(inputs).detach()
        lora_config = peft.LoraConfig(r=320, lora_alpha=640, bias='none')
        assert lora_config.init_lora_weights is True
        adapted = Linear(base, 'default', config=lora_config, r=320, lora_alpha=640)
        assert torch.count_nonzero(adapted.lora_B['default'].weight).item() == 0
        assert torch.equal(before, adapted(inputs).detach())
        adapters.append(adapted.lora_A['default'].weight.detach().clone())
        assertions[name] = {'rank': 320, 'alpha': 640, 'seed': 20261215, 'b_nonzero': 0,
                            'toy_bfloat16_output_bitwise_equal': True,
                            'resume_disabled': True, 'pretrained_lora_absent': True}
    assert torch.equal(*adapters)
    from verl.workers.engine.fsdp import transformer_impl
    implementation = inspect.getsource(transformer_impl.FSDPEngineWithLMHead._build_lora_module)
    assert 'LoraConfig(**lora_config)' in implementation
    report = {'assertions': assertions, 'same_seed_lora_a_bitwise_equal': True,
              'peft_version': peft.__version__,
              'implementation_sha256': hashlib.sha256(implementation.encode()).hexdigest(),
              'note_zh': '库语义与生产初始化源码审计及同rank/alpha的bf16线性层验证，不冒称实际9B模型前向逐位桥接；默认B=0使新LoRA初始增量为零，optimizer不恢复。'}
    production_uri = 'az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4a/_execution/effective_config.yaml'
    with bf.BlobFile(production_uri, 'rb') as stream:
        raw = stream.read()
    differences = {'production': production_uri, 'production_sha256': hashlib.sha256(raw).hexdigest(),
                   'differences': config_differences(yaml.safe_load(raw), configs['c'])}
    comparison = WORK / 'production-config-diff.json'
    comparison.write_text(json.dumps(differences, ensure_ascii=False, indent=2))
    bf.copy(str(comparison), OUTPUT + comparison.name, overwrite=True)
    path = WORK / 'initialization-audit.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    bf.copy(str(path), OUTPUT + path.name, overwrite=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
