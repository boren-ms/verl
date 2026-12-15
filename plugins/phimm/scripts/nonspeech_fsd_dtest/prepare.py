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
"""Generate verl manifests for the nonspeech FSD DTEST (16k and 8k).

Source: MoE ``test.jsonl`` from
highperf01swn/data/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword/<set>/.
Audio is expected under the same relative path on orngwus2cresco
(``SOURCE_ROOT``); every reference is empty, so scoring uses
``asr_eval.non_speech_eval`` (SER).

  python prepare.py --source-dir tmp/nonspeech_fsd/meta --output tmp/nonspeech_fsd/derived [--publish]

``--source-dir`` holds ``test.jsonl`` (16k) and ``8k/test.jsonl``.
"""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SET = "FSD_Dev_Remove_Speech_Singing_DTEST_remove-122utts"
ORIGINAL_ROOT = "https://highperf01swn.blob.core.windows.net/data/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword"
MOE_ROOT = "/datablob1/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword"
SOURCE_ROOT = "az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/ghostword"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/nonspeech_fsd_dtest_20261214_v1"
VARIANTS = {
    # name: (corpus name, source subdir, data_source, TxFlow id)
    "16k": (SET, ".", "nonspeech_fsd", "668461a9-8134-4dda-9fb2-ca15dba56f9b"),
    "8k": (SET + "_8k", "8k", "nonspeech_fsd_8k", "a0bc1567-71bc-4dc7-ac6f-8e36be781eac"),
}


def convert(rows, corpus):
    if not rows or len({r["UUID"] for r in rows}) != len(rows):
        raise ValueError(f"Empty dataset or duplicate UUIDs: {corpus}")
    prefix = f"{MOE_ROOT}/{corpus}/wav/"
    out = []
    for row in rows:
        if row["CorpusName"] != corpus or row["locale"] != "en-US":
            raise ValueError(f"Source identity mismatch: {row['UUID']}")
        path = row["WavPath"]
        name = path[len(prefix) :]
        if not path.startswith(prefix) or "/" in name or ".." in name:
            raise ValueError(f"Unexpected audio path: {path}")
        if row["Transcription"] or row["DisplayTranscription"]:
            raise ValueError(f"Non-empty reference: {row['UUID']}")
        uri = f"{SOURCE_ROOT}/{corpus}/wav/{name}"
        out.append(
            dict(
                id=row["UUID"],
                audio_path=[uri],
                parent_audio_path=uri,
                text="",
                language="English",
                locale="en-US",
                n_segments=1,
                reference_scope="parent",
                source_manifest=f"{ORIGINAL_ROOT}/{corpus}/test.jsonl",
            )
        )
    return out


def immutable_write(uri, raw):
    import blobfile as bf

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-dir", type=Path, default=REPO / "tmp/nonspeech_fsd/meta")
    ap.add_argument("--output", type=Path, default=REPO / "tmp/nonspeech_fsd/derived")
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    catalog = []
    for variant, (corpus, subdir, data_source, txflow) in VARIANTS.items():
        raw = (args.source_dir / subdir / "test.jsonl").read_bytes()
        rows = convert([json.loads(line) for line in raw.splitlines() if line.strip()], corpus)
        derived = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{variant}.jsonl").write_bytes(derived)
        uri = f"{OUTPUT_ROOT}/{variant}.jsonl"
        if args.publish:
            immutable_write(uri, derived)
        catalog.append(
            dict(
                variant=variant,
                corpus=corpus,
                data_source=data_source,
                txflow_id=txflow,
                source_manifest=f"{ORIGINAL_ROOT}/{corpus}/test.jsonl",
                audio_root=f"{SOURCE_ROOT}/{corpus}/wav/",
                manifest=uri,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                manifest_sha256=hashlib.sha256(derived).hexdigest(),
                recordings=len(rows),
            )
        )
    result = dict(
        datasets=catalog,
        scoring="recipe/phimm/reward/asr_eval.py:non_speech_eval (SER: non-empty cleaned hypothesis = 1 error)",
    )
    (HERE / "catalog.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(dict(datasets=len(catalog), recordings=[d["recordings"] for d in catalog], published=args.publish))
    )


if __name__ == "__main__":
    main()
