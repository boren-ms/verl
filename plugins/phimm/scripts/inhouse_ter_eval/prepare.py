# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare (never submit) standalone baseline/Ctx RL evaluations on the en-US TER suite."""

import argparse
import hashlib
import json
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "plugins/phimm/src"), str(REPO / "plugins/qwen35_audio/src"), str(REPO)]

from hydra import compose, initialize_config_dir  # noqa: E402 - import after runtime setup/checks
from omegaconf import OmegaConf  # noqa: E402 - import after runtime setup/checks

from recipe.phimm.data.inhouse_dtest_enus import (  # noqa: E402 - import after runtime setup/checks
    DATA_SOURCES,
    OUTPUT_ROOTS,
    SUITES,
)

MODELS = {
    "baseline": "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611-qwen3-5-9b-s2-vi-vn-it-it-flashenc-s2init-sft-only-contlora-mtpunfrozen-adapterfrozen-40steps-bv-notxt-lid/40_merged/qwen_hf/",
    "ctx_rl": "az://orngwus2cresco/data/boren/outputs/v2611/remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256/global_step_2082/hf_export",
}
EXPECTED = dict(zip(DATA_SOURCES["ter"].values(), [(32, 731), (10, 740), (5, 596), (5, 734), (113, 774)], strict=True))


def build_config(case, model, experiment, nnodes, gpus, missing_only=False):
    enabled = case == "ctx_rl"
    overrides = [
        f"actor_rollout_ref.model.path={model}",
        "actor_rollout_ref.model.lora_rank=0",
        f"trainer.experiment_name={experiment}",
        "trainer.project_name=v2611_eval",
        f"trainer.nnodes={nnodes}",
        f"trainer.n_gpus_per_node={gpus}",
        "trainer.resume_mode=disable",
        "trainer.val_only=true",
        f"asr.context_aware.enable={str(enabled).lower()}",
        "asr.context_aware.validation_source=generated",
        "asr.context_aware.mode=text",
        "asr.context_aware.max_history=2",
        f"asr.context_aware.chain_size={-1 if enabled else 1}",
        "data.max_audio_dur=60",
    ]
    OmegaConf.register_new_resolver("eval", lambda expr: eval(expr, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(
        config_dir=str(REPO / "plugins/phimm/src/recipe/phimm/config/v2611_dev/eval"), version_base=None
    ):
        cfg = compose(config_name="eval_enus_ter_missing" if missing_only else "eval_enus_ter", overrides=overrides)
    OmegaConf.resolve(cfg)
    datasets = [entry for group in cfg.data.val_data for entry in group]
    expected_paths = [f"{OUTPUT_ROOTS['ter']}/{name}.jsonl" for name in SUITES["ter"]]
    sources = list(DATA_SOURCES["ter"].values())
    if missing_only:
        expected_paths = [expected_paths[0], expected_paths[4]]
        sources = [sources[0], sources[4]]
    if [d.jsonl_paths for d in datasets] != expected_paths:
        raise ValueError("Config must select exactly the five TER manifests, in order")
    for d, source in zip(datasets, sources, strict=True):
        if dict(d.add_task_info) != {"style": "display", "language": "English", "lang_hint": True}:
            raise ValueError("Display task and English language hint are required")
        if d.post_process.add_field.fields.data_source != source:
            raise ValueError("Changed dataset routing")
    if set(cfg.rewards) != {"val_inhouse_ter"} or dict(cfg.rewards.val_inhouse_ter.reward_kwargs) != {
        "locale": "en-us",
        "compute_eer": False,
    }:
        raise ValueError("Only the native in-house TER scorer is allowed")
    if set(cfg.reward_map) != set(EXPECTED) or set(cfg.reward_map.values()) != {"val_inhouse_ter"}:
        raise ValueError("Unexpected scorer routing")
    if not cfg.trainer.val_only or cfg.trainer.resume_mode != "disable" or cfg.actor_rollout_ref.model.lora_rank != 0:
        raise ValueError("Requires standalone validation with a merged checkpoint")
    return cfg, overrides


def check_manifests():
    import blobfile as bf

    evidence = []
    for name, source in DATA_SOURCES["ter"].items():
        uri = f"{OUTPUT_ROOTS['ter']}/{name}.jsonl"
        with bf.BlobFile(uri, "rb") as stream:
            raw = stream.read()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        counts = len(rows), sum(len(r["audio_path"]) for r in rows)
        if counts != EXPECTED[source] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Unexpected parent/segment coverage: {source}: {counts}")
        if any(r["data_source"] != source or not r["text"] or not r["audio_path"] for r in rows):
            raise ValueError(f"Invalid source/reference/segments: {source}")
        evidence.append(
            dict(dataset=source, uri=uri, parents=counts[0], segments=counts[1], sha256=hashlib.sha256(raw).hexdigest())
        )
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["baseline", "rl_noctx", "ctx_rl", "both", "three"], default="both")
    p.add_argument("--model-uri", help="Override the checkpoint for a single selected case")
    p.add_argument(
        "--experiment-prefix",
        default="enus-ter-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6],
    )
    p.add_argument("--nnodes", type=int, default=1)
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--check-data",
        action="store_true",
        help="Read all five manifests and verify exact coverage; no GPU or decoding",
    )
    p.add_argument(
        "--missing-only",
        action="store_true",
        help="Decode only Conversation and Dictation; reuse the other three datasets",
    )
    args = p.parse_args()
    if args.model_uri and args.case in ("both", "three"):
        p.error("--model-uri requires one --case")
    if (
        args.nnodes < 1
        or args.gpus_per_node < 1
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment_prefix)
    ):
        p.error("Positive topology and a simple unique experiment prefix are required")
    manifest_evidence = check_manifests() if args.check_data else None
    cases = (
        ["baseline", "rl_noctx", "ctx_rl"]
        if args.case == "three"
        else ["baseline", "ctx_rl"]
        if args.case == "both"
        else [args.case]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        experiment = args.experiment_prefix + "-" + case
        cfg, overrides = build_config(
            case,
            args.model_uri or MODELS["baseline" if case == "baseline" else "ctx_rl"],
            experiment,
            args.nnodes,
            args.gpus_per_node,
            args.missing_only,
        )
        dest = args.output_dir / case
        dest.mkdir(exist_ok=True)
        if (dest / "plan.json").exists():
            raise FileExistsError(f"Refusing to overwrite an existing plan: {dest}")
        yaml = OmegaConf.to_yaml(cfg)
        (dest / "effective_config.yaml").write_text(yaml)
        config_name = "eval_enus_ter_missing" if args.missing_only else "eval_enus_ter"
        command = ["python", "-u", "-m", "recipe.phimm.main_asr_eval", "--config-name", config_name, *overrides]
        submit = [
            "python",
            "plugins/phimm/submit.py",
            "--evaluate",
            "--submission-id",
            experiment,
            "--config-name",
            config_name,
            *overrides,
        ]
        plan = dict(
            case=case,
            model_uri=cfg.actor_rollout_ref.model.path,
            experiment_name=experiment,
            submission_id=experiment,
            suite="ter",
            expected=EXPECTED,
            primary_aggregation="count_weighted",
            context=OmegaConf.to_container(cfg.asr.context_aware),
            overrides=overrides,
            topology=dict(nnodes=args.nnodes, gpus_per_node=args.gpus_per_node),
            result_root=cfg.asr.validation_remote_dir,
            metric="disfluencytolerant TER 2.22.1 / DisplayTranscription",
            resolved_config_sha256=hashlib.sha256(yaml.encode()).hexdigest(),
            manifest_evidence=manifest_evidence,
            command=command,
            submit_command=submit,
            config_name=config_name,
            decode_sources=["conversation", "dictation"] if args.missing_only else list(EXPECTED),
            reuse_sources=["meetings", "product", "shiproom"] if args.missing_only else [],
            preparation_only=True,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        (dest / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        for filename, cmd in [("run.sh", command), ("submit.sh", submit)]:
            (dest / filename).write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "# Run from the synced repository on audited GPU capacity.\n"
                'export PYTHONPATH="$PWD/plugins/phimm/src:$PWD/plugins/qwen35_audio/src:'
                '$PWD${PYTHONPATH:+:$PYTHONPATH}"\n'
                "exec " + shlex.join(cmd) + "\n"
            )
        print(f"{case}: {dest / 'plan.json'}\n  results: {plan['result_root']}")


if __name__ == "__main__":
    main()
