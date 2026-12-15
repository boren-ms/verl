# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Pin MoE Agent DTEST sources (8 datasets) and publish verl-format manifests.

Runs on a remote node (reads/writes az://). Mirrors short_audio_dtest/prepare.py:
source test.jsonl is kept byte-for-byte in the cache; the derived manifest only
renames fields. Also reads every WAV header to report durations.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import struct
from pathlib import Path

import blobfile as bf

SOURCE_ROOT = "az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/Agent"
MOE_PREFIX = "/datablob1/users/ruchaofan/Evaluation/InhouseASR_2605/Agent/"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/agent_dtest_20261213_v1"
DATASETS = [
    "Agent_DTEST_FY26Q1_en-US_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q1_fr-FR_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_de-DE_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_es-ES_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_es-MX_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_it-IT_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_ja-JP_DTEST_OfflineDataCollection",
    "Agent_DTEST_FY26Q3_pt-BR_DTEST_OfflineDataCollection",
]
LANGUAGES = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "ja": "Japanese",
    "pt": "Portuguese",
}


def immutable_write(uri, raw):
    if bf.exists(uri):
        with bf.BlobFile(uri, "rb") as stream:
            if stream.read() != raw:
                raise ValueError(f"Refusing to overwrite changed manifest: {uri}")
    else:
        with bf.BlobFile(uri, "wb") as stream:
            stream.write(raw)
    with bf.BlobFile(uri, "rb") as stream:
        if stream.read() != raw:
            raise ValueError(f"Published readback differs: {uri}")


def wav_info(uri):
    with bf.BlobFile(uri, "rb") as stream:
        head = stream.read(4096)
    size = bf.stat(uri).size
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return dict(uri=uri, ok=False, reason="not RIFF/WAVE")
    pos, fmt, data_len = 12, None, None
    while pos + 8 <= len(head):
        cid, clen = head[pos : pos + 4], struct.unpack("<I", head[pos + 4 : pos + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", head[pos + 8 : pos + 24])
        if cid == b"data":
            data_len = min(clen, size - pos - 8)
            break
        pos += 8 + clen + (clen & 1)
    if fmt is None or data_len is None:
        return dict(uri=uri, ok=False, reason="no fmt/data")
    _, ch, sr, byte_rate, _, bits = fmt
    return dict(uri=uri, ok=True, sr=sr, ch=ch, bits=bits, dur=data_len / byte_rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    catalog = []
    for domain in DATASETS:
        locale = re.search(r"_([a-z]{2}-[A-Z]{2})_", domain).group(1)
        src = f"{SOURCE_ROOT}/{domain}/test.jsonl"
        local = args.cache_dir / "source" / domain / "test.jsonl"
        local.parent.mkdir(parents=True, exist_ok=True)
        with bf.BlobFile(src, "rb") as stream:
            raw = stream.read()
        local.write_bytes(raw)
        with bf.BlobFile(f"{SOURCE_ROOT}/{domain}/txflow_id.txt", "rb") as stream:
            txflow = stream.read().decode().strip()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        ids = [row["UUID"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate UUIDs in {domain}")
        out, problems = [], []
        for row in rows:
            if row["locale"].lower() != locale.lower():
                problems.append(("locale", row["UUID"], row["locale"]))
            path = row["WavPath"]
            if not path.startswith(MOE_PREFIX + domain + "/wav/"):
                raise ValueError(f"unexpected path {path}")
            uri = SOURCE_ROOT + "/" + path[len(MOE_PREFIX) :]
            disp = row.get("DisplayTranscription")
            if not isinstance(disp, str):
                problems.append(("no_display", row["UUID"], None))
                disp = ""
            out.append(
                dict(
                    id=row["UUID"],
                    audio_path=[uri],
                    parent_audio_path=uri,
                    text=disp,
                    entity_transcription=row.get("Transcription", ""),
                    language=LANGUAGES[locale[:2]],
                    locale=locale,
                    n_segments=1,
                    reference_scope="parent",
                    source_manifest=src,
                )
            )
        with cf.ThreadPoolExecutor(args.workers) as ex:
            infos = list(ex.map(wav_info, [item["audio_path"][0] for item in out]))
        bad = [info for info in infos if not info["ok"]]
        if problems or bad:
            raise ValueError(f"Invalid dataset {domain}: {problems[:5]}, bad audio: {bad[:5]}")
        durs = [info["dur"] for info in infos if info["ok"]]
        derived = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in out).encode()
        uri = f"{OUTPUT_ROOT}/{locale}/{domain}.jsonl"
        (args.cache_dir / "derived").mkdir(parents=True, exist_ok=True)
        (args.cache_dir / "derived" / f"{domain}.jsonl").write_bytes(derived)
        if args.publish:
            immutable_write(uri, derived)
        disf = sum("<disfluency>" in item["text"] for item in out)
        catalog.append(
            dict(
                dataset=domain,
                moe_row=domain.lower(),
                locale=locale,
                language=LANGUAGES[locale[:2]],
                txflow_id=txflow,
                source_manifest=src,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                manifest=uri,
                manifest_sha256=hashlib.sha256(derived).hexdigest(),
                recordings=len(out),
                empty_display=sum(not item["text"].strip() for item in out),
                display_differs_from_transcription=sum(item["text"] != item["entity_transcription"] for item in out),
                refs_with_disfluency_tag=disf,
                problems=problems[:20],
                n_problems=len(problems),
                bad_audio=len(bad),
                bad_audio_examples=bad[:5],
                hours=sum(durs) / 3600,
                dur_min=min(durs),
                dur_max=max(durs),
                dur_mean=sum(durs) / len(durs),
                over_30s=sum(duration > 30 for duration in durs),
                sample_rates=sorted({info["sr"] for info in infos if info["ok"]}),
                channels=sorted({info["ch"] for info in infos if info["ok"]}),
            )
        )
        print(
            json.dumps(
                {key: value for key, value in catalog[-1].items() if key not in ("problems", "bad_audio_examples")}
            ),
            flush=True,
        )
    res = dict(
        output_root=OUTPUT_ROOT,
        datasets=catalog,
        recordings=sum(dataset["recordings"] for dataset in catalog),
        hours=sum(dataset["hours"] for dataset in catalog),
    )
    (args.cache_dir / "catalog.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    if args.publish:
        immutable_write(OUTPUT_ROOT + "/catalog.json", (args.cache_dir / "catalog.json").read_bytes())
    print("TOTAL", res["recordings"], round(res["hours"], 3))


if __name__ == "__main__":
    main()
