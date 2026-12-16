"""静态检查训练配方继承和 prompt 渲染路径，不读取音频或运行模型。"""

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path("/tmp/bias-hotword-diagnosis-20261216")
SOURCE = ROOT / "source/plugins/phimm/src/recipe/phimm"
CONFIG = SOURCE / "config"
PATTERN = "Pay extra attention to the following phrases/words"


def merge(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def resolve(path, aliases, evidence):
    content = yaml.safe_load(path.read_text())
    evidence[str(path.relative_to(SOURCE))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {}
    for item in content.get("defaults", []):
        if not isinstance(item, str) or item == "_self_":
            continue
        name, _, package = item.partition("@")
        target = CONFIG / (name.lstrip("/") + ".yaml") if name.startswith("/") else path.parent / (name + ".yaml")
        if package.startswith("_") and package != "_global_":
            if target.exists():
                aliases[package] = yaml.safe_load(target.read_text())
                evidence[str(target.relative_to(SOURCE))] = hashlib.sha256(target.read_bytes()).hexdigest()
        elif target.exists() and name not in {"/ppo_trainer", "/reward/asr"}:
            merge(result, resolve(target, aliases, evidence))
    return merge(result, {key: value for key, value in content.items() if key != "defaults"})


def main():
    result = {}
    for version in ("v3", "v2d_eurs"):
        aliases, evidence = {}, {}
        config = resolve(
            CONFIG / f"v2611_dev/earnings/prompt_ctx/remax_2611s3a_org_sc23_{version}.yaml", aliases, evidence
        )
        quota = {item["name"]: item["sample"] for group in config["data"]["mix"] for item in group["datasource"]}
        specs = []
        for value in config["data"]["train_data"]:
            selected = aliases[value.removeprefix("${").removesuffix("}")]
            specs.extend(selected if isinstance(selected, list) else [selected])
        sources = []
        for spec in specs:
            post = spec["post_process"]
            source = post["add_field"]["fields"]["data_source"]
            renderer = spec.get("add_task_info", {})
            assert renderer and renderer["style"] in {"verb", "display"}
            sources.append(
                dict(
                    name=source,
                    sample_per_epoch=quota[source],
                    renderer=renderer,
                    manifest=spec.get("jsonl_paths"),
                    overwrites_original_prompt=True,
                    configured_bias_prompts=0,
                )
            )
        assert {item["name"] for item in sources} == set(quota)
        result[version] = dict(
            context=config["asr"]["context_aware"],
            epochs=config["trainer"].get("total_epochs"),
            expected_rows=config["asr"].get("expected_training_rows"),
            expected_steps=config["asr"].get("expected_training_steps"),
            total_training_steps=config["trainer"].get("total_training_steps"),
            source_rows_per_epoch=sum(quota.values()),
            configured_bias_instruction_rows=0,
            sources=sources,
            dependencies=evidence,
        )
    for name in ("data/prompts.py", "data/dataset.py", "agentic/context_prompt.py"):
        text = (SOURCE / name).read_text()
        result[name] = dict(
            sha256=hashlib.sha256(text.encode()).hexdigest(), instruction_literal_count=text.count(PATTERN)
        )
    (ROOT / "training-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                version: {
                    key: value for key, value in result[version].items() if key not in {"sources", "dependencies"}
                }
                for version in ("v3", "v2d_eurs")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
