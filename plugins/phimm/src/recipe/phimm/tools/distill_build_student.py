"""Build a layer-subset student from a Qwen3.5 audio HF checkpoint (Distil-Whisper style).

Decoder layers listed in ``--keep-layers`` are copied unchanged from the teacher and
renumbered 0..N-1 in the given order. Every other tensor (embeddings, audio encoder
and projector, final norm, lm_head, MTP head) is copied unchanged. ``config.json``
gets ``num_hidden_layers=N`` and the kept layers' ``layer_types``. All non-weight
files of the teacher directory are copied as they are.

The output is verified tensor by tensor against the teacher before it is accepted,
and ``construction.json`` records the layer map and the verification.

Example (D8, teacher groups 0 and 7):
    python -m recipe.phimm.tools.distill_build_student \
        --teacher /root/data/teacher_hf --output /root/data/D8 \
        --keep-layers 0,1,2,3,28,29,30,31 --variant D8
"""

import argparse
import datetime
import json
import re
import shutil
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
WEIGHTS = "model.safetensors"


def parse_layers(text):
    layers = [int(value) for value in text.split(",")]
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0:
        raise ValueError(f"--keep-layers must list distinct non-negative layer indices, got {text!r}")
    return layers


def student_key(key, layer_map):
    """Teacher tensor name -> student name, or None when the layer is dropped."""
    match = LAYER_KEY.match(key)
    if match is None:
        return key
    teacher_layer = int(match[1])
    if teacher_layer not in layer_map:
        return None
    return f"model.layers.{layer_map[teacher_layer]}.{match[2]}"


def student_config(config, keep_layers):
    n_teacher = config["num_hidden_layers"]
    if max(keep_layers) >= n_teacher:
        raise ValueError(f"Layer {max(keep_layers)} does not exist; the teacher has {n_teacher} layers")
    config = dict(config)
    config["num_hidden_layers"] = len(keep_layers)
    if "layer_types" in config:
        assert len(config["layer_types"]) == n_teacher
        config["layer_types"] = [config["layer_types"][index] for index in keep_layers]
    return config


def build(teacher, output, keep_layers, variant):
    teacher, output = Path(teacher), Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists; refusing to overwrite")
    teacher_config = json.loads((teacher / "config.json").read_text())
    config = student_config(teacher_config, keep_layers)
    layer_map = {teacher_layer: index for index, teacher_layer in enumerate(keep_layers)}

    tensors, mapping = {}, {}
    with safe_open(teacher / WEIGHTS, framework="pt") as reader:
        metadata = reader.metadata()
        teacher_keys = list(reader.keys())
        for key in teacher_keys:
            name = student_key(key, layer_map)
            if name is not None:
                tensors[name] = reader.get_tensor(key).clone()
                mapping[name] = key
    kept_layers = {int(LAYER_KEY.match(key)[1]) for key in mapping.values() if LAYER_KEY.match(key)}
    assert kept_layers == set(keep_layers), f"teacher layers found {sorted(kept_layers)} != {keep_layers}"

    output.mkdir(parents=True)
    for path in teacher.iterdir():
        if path.is_file() and path.name not in (WEIGHTS, "config.json"):
            shutil.copy2(path, output / path.name)
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    save_file(tensors, output / WEIGHTS, metadata=metadata)
    del tensors

    verify(teacher, output, mapping)
    teacher_params = parameter_count(teacher / WEIGHTS)
    student_params = parameter_count(output / WEIGHTS)
    record = {
        "变体": variant,
        "时间_PST": datetime.datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "教师": str(teacher),
        "保留教师层": keep_layers,
        "层映射": {str(index): [teacher_layer] for teacher_layer, index in layer_map.items()},
        "layer_types": config.get("layer_types"),
        "教师参数量": teacher_params,
        "学生参数量": student_params,
        "张量数": len(mapping),
        "非层张量": sorted(name for name in mapping if not LAYER_KEY.match(name)),
        "校验": "学生每张量与教师对应张量逐元素相同（torch.equal，dtype 与 shape 相同）",
    }
    (output / "construction.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def verify(teacher, output, mapping):
    with safe_open(output / WEIGHTS, framework="pt") as student, safe_open(teacher / WEIGHTS, framework="pt") as source:
        names = set(student.keys())
        assert names == set(mapping), f"student tensors differ from the plan: {sorted(names ^ set(mapping))[:5]}"
        for name, key in mapping.items():
            a, b = student.get_tensor(name), source.get_tensor(key)
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), f"{name} != teacher {key}"


def parameter_count(path):
    with safe_open(path, framework="pt") as reader:
        return sum(_numel(reader.get_slice(key).get_shape()) for key in reader.keys())


def _numel(shape):
    total = 1
    for size in shape:
        total *= size
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--keep-layers", required=True, type=parse_layers)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    record = build(args.teacher, args.output, args.keep_layers, args.variant)
    print(
        json.dumps(
            {key: record[key] for key in ("变体", "保留教师层", "layer_types", "学生参数量", "张量数")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
