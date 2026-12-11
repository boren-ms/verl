"""Prepare and verify the E8 OpenLong manifests and fully composed configs."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import blobfile as bf
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from recipe.phimm.tools.openlong_resegment import main as resegment

MODEL = "az://orngwus2cresco/data/boren/outputs/v2611/longform_asr/v2d_eurs_step1400_hf"
ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/OpenLong_longform_asr_v1"
OUT = Path("/root/longform/r4")


def flatten(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(flatten(child, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            result.update(flatten(child, f"{prefix}[{index}]"))
    else:
        result[prefix] = value
    return result


def main():
    import ray
    from transformers import AutoProcessor

    from recipe.phimm.data.prompts import get_task_prompt
    from recipe.phimm.utils.audio import load_audio
    from verl.utils.fs import copy_to_local

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    importlib.import_module("hf_qwen35_audio")
    OUT.mkdir(parents=True, exist_ok=True)
    ray.init(address="auto", log_to_driver=False)
    resources = ray.cluster_resources()
    assert resources.get("GPU") == 8, resources
    ray.shutdown()
    print("RAY", resources, flush=True)
    configs = {}
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    directory = Path("plugins/phimm/src/recipe/phimm/config/v2611_dev/eval").resolve()
    for seconds in (60, 90, 120, 180):
        name = f"eval_longform_v2d_eurs_h0_merge{seconds}s_zip"
        with initialize_config_dir(config_dir=str(directory), version_base=None):
            config = compose(
                config_name=name,
                overrides=[
                    f"actor_rollout_ref.model.path={MODEL}",
                    "actor_rollout_ref.model.lora_rank=0",
                    "trainer.experiment_name=EXP",
                    "trainer.resume_mode=disable",
                    "trainer.nnodes=1",
                    "trainer.n_gpus_per_node=8",
                    "trainer.logger=[console]",
                ],
            )
        configs[seconds] = OmegaConf.to_container(config, resolve=True)
        (OUT / f"effective_{seconds}s.yaml").write_text(yaml.safe_dump(configs[seconds], sort_keys=False))
    baseline = flatten(configs[60])
    diffs = {}
    for seconds in (90, 120, 180):
        current = flatten(configs[seconds])
        diffs[seconds] = {
            key: [baseline.get(key), current.get(key)]
            for key in sorted(set(baseline) | set(current))
            if baseline.get(key) != current.get(key)
        }
        allowed_lengths = {
            "actor_rollout_ref.rollout.custom.validation_response_length",
            "actor_rollout_ref.rollout.response_length",
            "data.max_response_length",
            "data.max_model_length",
            "distillation.teacher_models.teacher_model.inference.response_length",
        }
        unexpected = [
            key
            for key in diffs[seconds]
            if not key.startswith("_") and not key.endswith(".jsonl_paths") and key not in allowed_lengths
        ]
        assert not unexpected, unexpected
        config = configs[seconds]
        assert not config["asr"]["context_aware"]["enable"]
        assert config["data"]["truncation"] == "error"
        assert config["data"]["max_audio_dur"] is None
        cap = 1536 if seconds == 180 else 1024
        assert config["actor_rollout_ref"]["rollout"]["custom"]["validation_response_length"] == cap
        assert config["actor_rollout_ref"]["rollout"]["response_length"] >= cap
        assert config["data"]["max_model_length"] >= config["data"]["max_prompt_length"] + cap
        if args.config_only:
            continue
        resegment(
            [
                "--mode",
                "merge",
                "--seconds",
                str(seconds),
                "--output-dir",
                str(OUT / f"merge{seconds}s"),
                "--publish-root",
                f"{ROOT}/merge{seconds}s",
            ]
        )
    (OUT / "config_diff.json").write_text(json.dumps(diffs, indent=2))
    print("CONFIG_DIFF", json.dumps(diffs), flush=True)
    if args.config_only:
        return
    model_path = copy_to_local(MODEL)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    prompt = get_task_prompt(style="verb", language="English", lang_hint=True)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    text_tokens = sum(len(tokenizer(part).input_ids) for part in text.split("<audio>"))
    audit = {
        "model": MODEL,
        "model_local": model_path,
        "prompt": text,
        "text_tokens": text_tokens,
        "ray_resources": resources,
        "windows": {},
    }
    for seconds in (90, 120, 180):
        rows = [
            json.loads(line)
            for path in (OUT / f"merge{seconds}s").rglob("data_zip.jsonl")
            for line in path.read_text().splitlines()
        ]
        longest = max(rows, key=lambda row: row["seg_end"] - row["seg_start"])
        maximum = longest["seg_end"] - longest["seg_start"]
        assert maximum <= seconds + 1e-6
        audio = load_audio(longest, None)
        actual = len(audio[0]) / audio[1]
        assert abs(actual - maximum) < 0.002, (actual, maximum)
        inputs = processor(text=[text], audios=[audio], return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        audio_tokens = int(inputs["audio_embed_sizes"][0])
        assert prompt_tokens == text_tokens + audio_tokens
        assert prompt_tokens < configs[seconds]["data"]["max_prompt_length"]
        entry = {
            "segments": len(rows),
            "max_seconds": maximum,
            "actual_audio_seconds": actual,
            "longest_audio_path": longest["audio_path"],
            "audio_tokens": audio_tokens,
            "prompt_tokens": prompt_tokens,
            "max_prompt_length": 4096,
            "response_cap": 1536 if seconds == 180 else 1024,
            "audio_or_prompt_truncated": False,
        }
        audit["windows"][seconds] = entry
        print("INPUT_AUDIT", seconds, json.dumps(entry), flush=True)
    completion = bf.BlobFile(f"{MODEL}/completion.json", "r") if bf.exists(f"{MODEL}/completion.json") else None
    if completion:
        with completion:
            audit["export_completion"] = json.load(completion)
    audit["model_config_sha256"] = hashlib.sha256((Path(model_path) / "config.json").read_bytes()).hexdigest()
    (OUT / "preflight.json").write_text(json.dumps(audit, indent=2))
    (OUT / "preflight.done").write_text("OK\n")


if __name__ == "__main__":
    main()
