"""对官方配对音频和LS诊断样例测量相同的信号统计。"""

import json
from collections import defaultdict
from pathlib import Path

import blobfile as bf
import numpy as np
import soundfile as sf

from recipe.phimm.tools.ls_urgent_simulate import read_source, signal_statistics
from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, read_meta, write_json

ROOT = Path("/tmp/ls_urgent_sim/step1")


def main():
    meta = read_meta("/tmp/urgent24_offset_task/meta.tsv")
    groups = defaultdict(list)
    for row in meta:
        key = (augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"], row["rir_uid"] != "none")
        groups[key].append(row["id"])
    # 每组2句，按id排序，不查看音频或ASR错误。
    identifiers = {identifier for key in sorted(groups) for identifier in sorted(groups[key])[:2]}
    output = []
    samples = ROOT / "signal_samples"
    samples.mkdir(exist_ok=True)
    for label, dataset in (("clean", "urgent2024_clean"), ("noisy", "urgent2024")):
        target = ROOT / ("official_" + label + "_manifest.jsonl")
        bf.copy(
            "az://orngwus2cresco/data/boren/data/openasr_jsonl/" + dataset + "/data_zip.jsonl",
            str(target),
            overwrite=True,
        )
        manifest = {row["id"]: row for row in map(json.loads, target.read_text().splitlines())}
        for identifier in sorted(identifiers):
            audio, rate = read_source(manifest[identifier]["audio_path"])
            statistics = signal_statistics(audio[:, 0], rate)
            output.append({"dataset": "URGENT/" + label, "id": identifier, "fs": rate, **statistics})
            sf.write(samples / ("urgent_" + identifier + "_" + label + ".wav"), audio, rate, subtype="PCM_16")
    for directory in sorted((ROOT / "renders").iterdir()):
        if directory.name.endswith("_probe"):
            continue
        for record in json.loads((directory / "diagnostics.json").read_text()):
            for label in ("dry", "reference", "noisy"):
                stats = dict(record[label])
                if label == "dry":
                    # 使用与noisy相同的增益，避免响度归一化制造假的能量差。
                    stats["rms"] *= record["scale"]
                    stats["peak"] *= record["scale"]
                output.append(
                    {"dataset": directory.name + "/" + label, "id": record["id"], "fs": record["plan"]["fs"], **stats}
                )
    write_json(ROOT / "signal_statistics.json", output)
    grouped = defaultdict(list)
    for row in output:
        grouped[row["dataset"]].append(row)
    lines = [
        "## 样例音频信号统计",
        "",
        "官方按none/bandwidth/clipping×RIR六组各取id排序前2句，LS每版取清单前12句；"
        "样例在查看WER前固定。表中为样例中位数，只作诊断，不代表总体匹配。"
        "LS dry使用与noisy相同的缩放，reference为early RIR；官方clean已含early RIR。",
        "",
        "| 样例组 | 条数 | RMS | peak | crest dB | rolloff95 Hz | ≥4k功率占比 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rows in sorted(grouped.items()):
        values = {
            key: float(np.median([row[key] for row in rows]))
            for key in ("rms", "peak", "crest_db", "rolloff95_hz", "above4k_power_fraction")
        }
        lines.append(
            f"| {label} | {len(rows)} | {values['rms']:.5f} | {values['peak']:.5f} | "
            f"{values['crest_db']:.3f} | {values['rolloff95_hz']:.1f} | "
            f"{100 * values['above4k_power_fraction']:.3f} |"
        )
    (ROOT / "signals.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
