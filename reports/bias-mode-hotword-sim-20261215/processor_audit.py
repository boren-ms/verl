import hashlib
import json
from pathlib import Path

import blobfile as bf

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "v3": "az://orngwus2cresco/data/boren/outputs/v2611/remax_2611s3a_org_sc23_v3/global_step_1826/hf_export",
    "openlong": "az://orngwus2cresco/data/boren/outputs/v2611/longform_asr/v2d_eurs_step1400_hf",
}
result = {}
for model, source in SOURCES.items():
    destination = ROOT / (model + "-processor")
    destination.mkdir(exist_ok=True)
    result[model] = {}
    for filename in (
        "processing_qwen3_5_audio.py",
        "preprocessor_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        remote = source + "/" + filename
        if not bf.exists(remote):
            continue
        assert bf.stat(remote).size < 2 * 1024 * 1024
        local = destination / filename
        bf.copy(remote, str(local), overwrite=True)
        result[model][filename] = {
            "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
            "bytes": local.stat().st_size,
        }
        if filename.endswith("json"):
            config = json.loads(local.read_text())
            result[model][filename]["config"] = {
                key: value for key, value in config.items() if not isinstance(value, dict | list)
            }
(ROOT / "processor-audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
