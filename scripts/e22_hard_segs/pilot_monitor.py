import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path

from ray.job_submission import JobSubmissionClient


def metrics_rows(text):
    rows = {}
    for line in text.splitlines():
        match = re.search(r'\bstep:(\d+) - ', line)
        if not match:
            continue
        values = {}
        for field in line[match.end():].split(' - '):
            key, separator, value = field.rpartition(':')
            if separator:
                try:
                    values[key] = float(value.strip())
                except ValueError:
                    pass
        rows[int(match[1])] = values
    return [{'step': step, **values} for step, values in sorted(rows.items())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--until-step', type=int, default=300)
    parser.add_argument('--poll-seconds', type=int, default=60)
    arguments = parser.parse_args()
    client = JobSubmissionClient('http://localhost:8265')
    work = Path('/root/e22-pilot-monitor') / arguments.job
    work.mkdir(parents=True, exist_ok=True)
    while True:
        state = str(client.get_job_status(arguments.job)).lower().rsplit('.', 1)[-1]
        text = client.get_job_logs(arguments.job)
        secret = os.environ.get('WANDB_API_KEY')
        if secret:
            text = text.replace(secret, '<redacted>')
        (work / 'ray.log').write_text(text)
        metrics = metrics_rows(text)
        (work / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        summary = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   'job': arguments.job, 'state': state, 'log_bytes': len(text.encode()),
                   'last_metrics': metrics[-1] if metrics else None,
                   'tail': [line[:500] for line in text.splitlines()[-3:]]}
        (work / 'status.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        display = dict(summary)
        if metrics:
            display['last_metrics'] = {key: value for key, value in metrics[-1].items()
                                       if key in ('step', 'actor/lr', 'actor/grad_norm',
                                                  'actor/perf/max_memory_allocated_gb',
                                                  'actor/perf/max_memory_reserved_gb')
                                       or key.startswith('timing_s/')}
        print(json.dumps(display, ensure_ascii=False), flush=True)
        if state in ('failed', 'stopped'):
            raise SystemExit('训练作业异常结束；本监控器未停止或修改任何作业')
        if state == 'succeeded' or (metrics and metrics[-1]['step'] >= arguments.until_step):
            return
        time.sleep(arguments.poll_seconds)


if __name__ == '__main__':
    main()
