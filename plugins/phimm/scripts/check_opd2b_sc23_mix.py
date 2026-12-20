"""在远程节点用生产数据集核对 sc23 的父行、物理段与更新预算，不加载音频或模型。"""

import argparse
import csv
import hashlib
import json
import socket
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo


def summarize_rows(rows, batch_size, steps, samples_per_segment, dp_size, start_step=0):
    """Count complete production-order parent batches without splitting context chains."""
    if min(batch_size, steps, samples_per_segment, dp_size) <= 0 or start_step < 0:
        raise ValueError("Batch size, steps, samples and DP size must be positive; start step must be nonnegative")
    required = batch_size * steps
    consumed = 0
    counts = []
    sources = Counter()
    parents = Counter()
    fingerprint = hashlib.sha256()
    current = 0
    for row in rows:
        if consumed == required:
            break
        paths = row.get("audio_path")
        segments = len(paths) if isinstance(paths, list) else 1
        if segments < 1:
            raise ValueError("An ASR parent cannot have zero segments")
        source = row["data_source"]
        sources[source] += segments
        parents[source] += 1
        fingerprint.update(json.dumps([source, paths], sort_keys=True, ensure_ascii=False).encode())
        fingerprint.update(b"\n")
        current += segments
        consumed += 1
        if consumed % batch_size == 0:
            replies = current * samples_per_segment
            counts.append(
                {
                    "global_step": start_step + len(counts) + 1,
                    "parent_rows": batch_size,
                    "response_segments": current,
                    "rollout_replies": replies,
                    "dp_padding_replies": (-replies) % dp_size,
                    "expected_actor_updates": 1,
                }
            )
            current = 0
    if consumed != required:
        raise ValueError(f"Expected {required} parent rows, got {consumed}")
    segment_counts = [row["response_segments"] for row in counts]
    return {
        "parent_rows": consumed,
        "physical_segments": sum(segment_counts),
        "segments_per_step": {"mean": mean(segment_counts), "min": min(segment_counts), "max": max(segment_counts)},
        "parent_rows_by_source": dict(parents),
        "physical_segments_by_source": dict(sources),
        "expected_actor_updates": len(counts),
        "consumed_source_audio_sha256": fingerprint.hexdigest(),
        "steps": counts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-name", default="rl_sc23", choices=["rl_sc23", "rl_sc23_f1", "rl_sc23_f2", "rl_sc23_f3"]
    )
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--dp-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive-commit", help="Commit read from the git archive global header")
    args = parser.parse_args(argv)

    import pyarrow as pa
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from recipe.phimm.agentic.dataset import ASRDataset

    root = Path(__file__).resolve().parents[3]
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
        config = compose(
            config_name=f"v2611_dev/opd2b/{args.config_name}",
            overrides=[f"hydra.searchpath=[file://{root / 'verl/trainer/config'}]"],
        )
    if config.data.shuffle or config.data.gen_batch_size != config.data.train_batch_size:
        raise ValueError("Audit requires ordered equal generation and training batches")
    if not config.asr.full_batch_actor_update:
        raise ValueError("Audit requires the reviewed full-batch actor-update switch")
    dataset = ASRDataset(config.data.train_files, None, config.data)
    if len(dataset) != config.asr.expected_training_rows:
        raise ValueError(f"Production dataset row count changed: {len(dataset)}")
    target = config.trainer.total_training_steps
    if args.config_name == "rl_sc23_f3" and args.start_step != 200:
        raise ValueError("F3 audit must explicitly use --start-step 200")
    if args.config_name != "rl_sc23_f3" and args.start_step != 0:
        raise ValueError("Fresh S1/F1/F2 audits must start at zero")
    report = summarize_rows(
        iter(dataset.ds),
        config.data.train_batch_size,
        target - args.start_step,
        config.actor_rollout_ref.rollout.n,
        args.dp_size,
        args.start_step,
    )
    report.update(
        {
            "time_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
            "hostname": socket.gethostname(),
            "code_commit": args.archive_commit
            or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "code_provenance": "git archive global header" if args.archive_commit else "git HEAD",
            "config_name": args.config_name,
            "dataset_rows": len(dataset),
            "dataset_fingerprint": dataset.ds._fingerprint,
            "dataset_steps_per_epoch": len(dataset) // config.data.train_batch_size,
            "target_global_step": target,
            "start_global_step": args.start_step,
            "dp_size": args.dp_size,
            "source_configs": OmegaConf.to_container(config.data.train_data, resolve=True),
            "mix": OmegaConf.to_container(config.data.mix, resolve=True),
        }
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "mix_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (args.output_dir / "segments_per_step.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["steps"][0]))
        writer.writeheader()
        writer.writerows(report["steps"])
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"steps", "source_configs"}}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
