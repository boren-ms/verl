"""Export a P3v3 FSDP LoRA checkpoint as a standalone MOSS HF directory (LoRA merged) for vLLM decoding.

usage: python -m vibevoice_asr.moss.rl_export CKPT_STEP_DIR BASE_MODEL_DIR OUT_DIR

``CKPT_STEP_DIR`` is ``.../global_step_N`` (contains ``actor/``). Steps:
1. ``verl.model_merger`` turns the actor FSDP shards into a HF state dict + ``lora_adapter``;
2. the base MOSS model is loaded (trust_remote_code), the adapter attached with PEFT and merged;
3. the merged weights are saved with the base model's code, tokenizer and processor files.
The merged LLM projection weights are checked to differ from the base (non-zero LoRA delta)
and every other tensor to be unchanged.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main(argv=None):
    argv = argv or sys.argv[1:]
    ckpt, base, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--trust-remote-code",
             "--local_dir", str(ckpt / "actor"), "--target_dir", tmp],
            check=True,
        )
        adapters = [p.parent for p in Path(tmp).rglob("adapter_config.json")]
        if len(adapters) != 1:
            raise ValueError(f"expected one LoRA adapter in the merged checkpoint, found {adapters}")
        model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, dtype=torch.bfloat16)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model = PeftModel.from_pretrained(model, adapters[0]).merge_and_unload()
        after = model.state_dict()
        changed = [k for k in before if not torch.equal(before[k], after[k])]
        bad = [k for k in changed if ".language_model.layers." not in k]
        if not changed or bad:
            raise ValueError(f"unexpected merge result: changed={len(changed)} outside LLM layers={bad[:5]}")
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        adapter_cfg = json.loads((adapters[0] / "adapter_config.json").read_text())
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("model.safetensors.index.json", "SHA256SUMS", "config.json"):
            shutil.copy2(f, out / f.name)
    # keep the base config (architectures/auto_map/dtype) verbatim
    shutil.copy2(base / "config.json", out / "config.json")
    meta = {
        "checkpoint": str(ckpt),
        "base": str(base),
        "changed_tensors": len(changed),
        "lora": {k: adapter_cfg.get(k) for k in ("r", "lora_alpha", "target_modules")},
        "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.safetensors"))},
    }
    (out / "p3v3_export.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "files"}, default=str))


if __name__ == "__main__":
    main()
