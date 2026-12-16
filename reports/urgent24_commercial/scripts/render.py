import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import blobfile as bf

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--offset", type=float, required=True)
parser.add_argument("--noise-root", default="noise_official")
parser.add_argument("--scheme", choices=["A", "B"], default="A")
args = parser.parse_args()
root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial"
plan = root / "plans" / args.name
output = root / "renders" / args.name
knobs = root / ("knobs_" + args.name + ".json")
knobs.write_text(
    json.dumps(
        {
            "snr_offsets": dict.fromkeys(["crowd", "transport", "urban", "indoor", "nature"], args.offset),
            "category_weights": {},
            "late_gain": 1.0,
        },
        indent=2,
    )
)
started = time.time()
if not plan.exists():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.phimm.tools.urgent24_commercial_plan",
            "--root",
            str(plan),
            "--meta",
            "/tmp/urgent24_offset_task/meta.tsv",
            "--noise-root",
            str(root / args.noise_root),
            "--rir-root",
            str(root / "rir"),
            "--seed",
            str(args.seed),
            "--knobs",
            str(knobs),
        ],
        check=True,
    )
provenance = {
    "noise_selection": json.loads((plan / "noise_selection.json").read_text()),
    "noise_assets": json.loads((root / args.noise_root / "candidate_statistics.json").read_text()),
    "rir_assets": json.loads((root / "rir/rir_signal_configuration.json").read_text()),
    "source_policy": "方案 A：仅 A 档替代素材；官方 early RIR 仅用于参考语音正规化逆。"
    if args.scheme == "A"
    else "方案 B：主人明确授权内部训练噪声，不等同于公开可商用；官方 early RIR 仅用于参考语音正规化逆。",
}
(plan / "source_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False))
if not output.exists():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.phimm.tools.urgent24_simulate",
            "render",
            "--meta",
            str(plan / "meta.tsv"),
            "--output",
            str(output),
            "--seed",
            str(args.seed),
            "--official-param",
            "--speech-kind",
            "reference",
            "--reference-rir-policy",
            "original-transfer",
            "--noise-scp",
            str(plan / "noises.scp"),
            "--rir-scp",
            str(plan / "rirs.scp"),
            "--source-provenance",
            str(plan / "source_provenance.json"),
            "--rir-source-provenance",
            str(root / "original_rir_source_provenance.json"),
            "--clean-manifest",
            str(root / "eval/clean_data_zip.jsonl"),
            "--clean-root",
            str(root / "eval/clean_audio"),
            "--official-checkout",
            str(root / "eval/urgent24_official_survey"),
            "--late-gain",
            "1.0",
        ],
        check=True,
    )
audit = json.loads((output / "audit.json").read_text())
if audit["status"] != "complete" or audit["completed"] != 1000:
    raise ValueError("渲染未完成，不能打包或解码。")
holdout = json.loads((root / "holdout.json").read_text())
dev = set(holdout["partitions"]["dev"])
rows = list(map(json.loads, (output / "data.jsonl").read_text().splitlines()))
selected = [row for row in rows if row["id"] in dev]
if len(selected) != 500:
    raise ValueError("dev 分区不是500条。")
(output / "dev.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
archive = root / (args.name + ".tar")
with tarfile.open(archive, "w") as stream:
    for filename in ["noisy", "data.jsonl", "dev.jsonl", "meta.tsv", "audit.json"]:
        source = output / filename
        stream.add(source, arcname=str(source.relative_to(root)))
bf.copy(str(archive), prefix + "/renders/" + archive.name, overwrite=True)
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
receipt = root / (args.name + ".package.json")
receipt.write_text(json.dumps({"sha256": digest, "bytes": archive.stat().st_size, "archive": archive.name}))
bf.copy(str(receipt), prefix + "/renders/" + receipt.name, overwrite=True)
for filename in ["data.jsonl", "dev.jsonl", "meta.tsv", "audit.json"]:
    bf.copy(str(output / filename), prefix + "/renders/" + args.name + "/" + filename, overwrite=True)
print(
    json.dumps(
        {
            "rendered": args.name,
            "seed": args.seed,
            "offset": args.offset,
            "wall_s": time.time() - started,
            "archive_bytes": archive.stat().st_size,
        }
    ),
    flush=True,
)
