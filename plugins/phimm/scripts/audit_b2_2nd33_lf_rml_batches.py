"""远程单线程复现生产 mix 顺序并审计段数、padding 和 optimizer updates。"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import datasets
import numpy as np

from recipe.phimm.agentic.dataset import mix_datasets

ORG = "az://orngwus2cresco/data/boren/data/Training/quartr_b2_2nd33_split_20261215_v1/quartr_b2_2nd33_org.jsonl"
PARENT = "az://orngwus2cresco/data/boren/data/Training/quartr_b2_2nd33_lf_rml_20261219_v1/quartr_b2_2nd33_lf_rml.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sources = []
    options = []
    for uri, count, name, size in (
        (ORG, 1, "quartr_b2_2nd33_org", 8214),
        (PARENT, 10, "quartr_b2_2nd33_lf_rml", 5476),
    ):
        with bf.BlobFile(uri, "r") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        assert len(rows) == size
        sources.append(
            datasets.Dataset.from_dict(
                {"data_source": [name] * size, "k": [count] * size, "seconds": [row["audio_length"] for row in rows]}
            )
        )
        options.append({"name": name, "sample": size, "shuffle": True})
    report = {
        "timestamp": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "note": (
            "生产 mix_datasets，seed42/43/source shuffle 与 seed42/group shuffle；无过滤或失败；n8；ppo128；epochs1"
        ),
        "variants": {},
    }
    for batch_size in (48, 128):
        mixed = mix_datasets(sources, [{"shuffle": True, "datasource": options}], batch_size, seed=42)
        count = np.asarray(mixed["k"])
        seconds = np.asarray(mixed["seconds"])
        epoch_steps = len(mixed) // batch_size
        epoch_count = int(np.ceil(256 / epoch_steps))
        usable = epoch_steps * batch_size
        steps = np.tile(count[:usable].reshape(epoch_steps, batch_size).sum(axis=1), epoch_count)[:256]
        audio = np.tile(seconds[:usable].reshape(epoch_steps, batch_size).sum(axis=1), epoch_count)[:256]
        updates = np.ceil(steps / 128).astype(int)
        report["variants"][str(batch_size)] = {
            "rows_per_step": batch_size,
            "controller_steps": 256,
            "steps_per_epoch": epoch_steps,
            "epoch_passes_required": epoch_count,
            "expected_segments_per_step": batch_size * 4.6,
            "actual_segments_per_step_mean": float(steps.mean()),
            "segment_p5_p50_p95": np.quantile(steps, [0.05, 0.5, 0.95]).tolist(),
            "first_ten_segments": steps[:10].tolist(),
            "all_steps_segments": steps.tolist(),
            "total_segments": int(steps.sum()),
            "sampled_segments_n8": int(steps.sum() * 8),
            "total_optimizer_updates": int(updates.sum()),
            "updates_per_step_histogram": dict(Counter(map(str, updates))),
            "padding_segments_n8": int((updates * 128 - steps).sum() * 8),
            "mean_audio_seconds_per_step": float(audio.mean()),
            "total_audio_hours_before_n8": float(audio.sum() / 3600),
            "assumes_dataloader_repeats_static_order": True,
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: {name: value for name, value in variant.items() if name != "all_steps_segments"}
                for key, variant in report["variants"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
