import argparse
import json
import os
import time
from pathlib import Path

import blobfile as bf
import ray


@ray.remote(num_gpus=1, num_cpus=1)
class Probe:
    def check(self):
        os.nice(19)
        import torch

        values = torch.randn(32, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        loss = values.square().mean()
        loss.backward()
        torch.cuda.synchronize()
        assert torch.isfinite(values.grad).all()
        return {'visible_device': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'device': torch.cuda.get_device_name(), 'backward_finite': True}


def main():
    import hf_qwen35_audio
    import recipe.phimm.main_asr_remax

    ray.init(address='auto', log_to_driver=False)
    resources = ray.cluster_resources()
    assert resources['GPU'] == 8
    actors = [Probe.remote() for _ in range(8)]
    try:
        checks = ray.get([actor.check.remote() for actor in actors])
        assert len({row['visible_device'] for row in checks}) == 8
    finally:
        for actor in actors:
            ray.kill(actor)
    assert os.environ.get('WANDB_API_KEY')
    assert os.environ.get('WANDB_BASE_URL') == 'https://msaip.wandb.io'
    assert os.environ.get('WANDB_ENTITY') == 'genai'
    assert os.environ.get('WANDB_PROJECT') == 'v2611'
    pool = os.environ['RCALL_JOB_NAME']
    report = {'pool': pool, 'ray_resources': resources, 'gpu_checks': checks,
              'wandb_key_present': True, 'wandb_base_url': os.environ['WANDB_BASE_URL'],
              'wandb_entity': os.environ['WANDB_ENTITY'], 'wandb_project': os.environ['WANDB_PROJECT'],
              'note_zh': '只核验凭据存在，不输出key；8GPU内核与backward通过，不冒称完整ASR训练或W&B服务端登录成功。'}
    path = Path('/root') / (pool + '-readiness.json')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    bf.copy(str(path), 'az://orngwus2cresco/data/boren/outputs/e22_hard_segs/stage2_filtered_pilot_20261215/'
            + pool + '-readiness.json', overwrite=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission-id')
    arguments = parser.parse_args()
    if not arguments.submission_id:
        main()
    else:
        from ray.job_submission import JobSubmissionClient

        client = JobSubmissionClient('http://localhost:8265')
        submission = arguments.submission_id
        if submission not in {job.submission_id for job in client.list_jobs()}:
            client.submit_job(submission_id=submission,
                              entrypoint='cd /root/code/verl && nice -n 19 python -u -m scripts.e22_hard_segs.pilot_readiness',
                              runtime_env={'env_vars': {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                                       'OPENBLAS_NUM_THREADS': '1'}})
        while True:
            status = str(client.get_job_status(submission)).lower().rsplit('.', 1)[-1]
            print(submission, status, flush=True)
            if status in ('succeeded', 'failed', 'stopped'):
                print(client.get_job_logs(submission), flush=True)
                assert status == 'succeeded'
                break
            time.sleep(10)
