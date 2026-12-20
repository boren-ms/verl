"""lora_parity compare: a failed adapter gate or LoRA module-coverage check must exit non-zero."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/diar_grpo_mwin/lora_parity.py"
TARGETS = ["layers.0.self_attn.q_proj", "layers.0.mlp.down_proj"]


def load():
    spec = importlib.util.spec_from_file_location("lora_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(out: Path, adapter_lp, merged_lp, active=TARGETS, outside=(), zero=()):
    teacher = {"w0": [1, 2, 3]}
    fsdp = [-0.1, -0.2, -0.3]
    path = {"greedy": teacher, "tf_argmax_match": teacher}
    (out / "teacher.json").write_text(json.dumps(teacher))
    (out / "hf_fsdp.json").write_text(
        json.dumps({**path, "tf_logprob": {"w0": fsdp}, "tf_logprob_nolora": {"w0": [-1.0, -1.0, -1.0]}})
    )
    lora_modules = {"active": list(active), "outside_decoder": list(outside)}
    (out / "vllm_adapter.json").write_text(
        json.dumps({**path, "tf_logprob": {"w0": adapter_lp}, "lora_modules": lora_modules})
    )
    (out / "vllm_merged.json").write_text(json.dumps({**path, "tf_logprob": {"w0": merged_lp}}))
    (out / "merge_stats.json").write_text(json.dumps({"layers": 2, "zero_delta": list(zero), "targets": TARGETS}))


def run(out):
    load().compare(Namespace(out=str(out), max_new_tokens=512))
    return json.loads((out / "report.json").read_text())


def test_pass_when_adapter_is_not_worse(tmp_path):
    write(tmp_path, [-0.1, -0.2, -0.3], [-0.11, -0.2, -0.32])
    report = run(tmp_path)
    assert report["gate_adapter_not_worse"] and report["lora_module_check"]["ok"]


def test_adapter_worse_than_merged_exits_non_zero(tmp_path):
    write(tmp_path, [-0.2, -0.2, -0.5], [-0.11, -0.2, -0.32])
    with pytest.raises(SystemExit) as err:
        run(tmp_path)
    assert err.value.code not in (0, None)


@pytest.mark.parametrize(
    "kwargs",
    [{"active": TARGETS[:1]}, {"active": [*TARGETS, "layers.0.mlp.up_proj"]}, {"outside": ["whisper_encoder.x"]}],
)
def test_module_coverage_mismatch_exits_non_zero(tmp_path, kwargs):
    write(tmp_path, [-0.1, -0.2, -0.3], [-0.11, -0.2, -0.32], **kwargs)
    with pytest.raises(SystemExit):
        run(tmp_path)


def test_adapter_vs_merged_only_without_fsdp(tmp_path):
    write(tmp_path, [-0.1, -0.2, -0.3], [-0.11, -0.2, -0.32])
    (tmp_path / "hf_fsdp.json").unlink()
    report = run(tmp_path)
    assert report["gate_adapter_not_worse"] is None and report["lora_module_check"]["ok"]
    assert set(report["tf_logprob_absdiff"]) == {"i_adapter~ii_merged"}
