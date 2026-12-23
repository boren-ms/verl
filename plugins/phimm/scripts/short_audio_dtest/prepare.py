# Copyright 2026 Bo Ren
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
"""Pin MoE ShortAudio sources and generate the exact requested evaluation suite.

Run after copying the original ShortAudio directories to Orange. Source JSONL
files are retained byte-for-byte; only the derived manifest uses verl fields.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import blobfile as bf

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "src/recipe/phimm/config"
SOURCE_ROOT = "az://orngwus2cresco/data/speech/users/ruchaofan/Evaluation/InhouseASR_2605/ShortAudio"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/short_audio_dtest_20261208_v1"
MODEL = (
    "az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/"
    "fast-llm-2611-qwen3-5-9b-s2-vi-vn-it-it-flashenc-s2init-sft-only-contlora-"
    "mtpunfrozen-adapterfrozen-40steps-bv-notxt-lid/40_merged/qwen_hf/"
)
LANGUAGES = {
    "ar": "Arabic",
    "de": "German",
    "es": "Spanish",
    "en": "English",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "tr": "Turkish",
    "zh": "Chinese",
}


def slug(value):
    return re.sub("[^a-z0-9]+", "_", value.lower()).strip("_")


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


def convert(rows, locale, domain):
    if not rows or len({r["UUID"] for r in rows}) != len(rows):
        raise ValueError(f"Empty dataset or duplicate UUIDs: {domain}")
    prefix = f"/datablob1/users/ruchaofan/Evaluation/InhouseASR_2605/ShortAudio/{locale}/{domain}/"
    output = []
    for row in rows:
        if row["locale"].lower() != locale.lower() or row["CorpusName"] != domain:
            raise ValueError(f"Source identity mismatch: {row['UUID']}")
        path = row["WavPath"]
        if not path.startswith(prefix + "wav/") or ".." in Path(path).parts:
            raise ValueError(f"Unexpected audio path: {path}")
        text = row.get("DisplayTranscription")
        if text is None:
            text = row["Transcription"]
        if not isinstance(text, str) or not isinstance(row["Transcription"], str):
            raise ValueError(f"Non-string reference: {row['UUID']}")
        uri = SOURCE_ROOT + "/" + locale + "/" + domain + "/" + path[len(prefix) :]
        output.append(
            dict(
                id=row["UUID"],
                audio_path=[uri],
                parent_audio_path=uri,
                text=text,
                entity_transcription=row["Transcription"],
                language=LANGUAGES[locale.split("-")[0]],
                locale=locale,
                n_segments=1,
                reference_scope="parent",
                source_manifest=f"{SOURCE_ROOT}/{locale}/{domain}/test.jsonl",
            )
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    references = list(csv.DictReader((HERE / "reference.tsv").open(), delimiter="\t"))
    catalog = []
    for ref in references:
        locale, domain = ref["Locale"], ref["Dataset"]
        path = args.cache_dir / "source" / locale / domain / "test.jsonl"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with bf.BlobFile(f"{SOURCE_ROOT}/{locale}/{domain}/test.jsonl", "rb") as stream:
                path.write_bytes(stream.read())
        raw = path.read_bytes()
        source_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        rows = convert(source_rows, locale, domain)
        source = slug(locale + "__" + domain)
        derived = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        uri = f"{OUTPUT_ROOT}/{locale}/{domain}.jsonl"
        local = args.cache_dir / "derived" / locale / (domain + ".jsonl")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(derived)
        if args.publish:
            immutable_write(uri, derived)
        catalog.append(
            dict(
                **ref,
                data_source=source,
                source_manifest=rows[0]["source_manifest"],
                manifest=uri,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                manifest_sha256=hashlib.sha256(derived).hexdigest(),
                recordings=len(rows),
                empty_display_references=sum(not r["text"].strip() for r in rows),
                empty_lexical_references=sum(not r["Transcription"].strip() for r in source_rows),
                reference_locale=locale.lower(),
            )
        )
    result = dict(
        model=MODEL,
        datasets=catalog,
        recordings=sum(d["recordings"] for d in catalog),
        reference_note="User table lists 12 scores. S3A mean=8.6616667%; shadow mean=9.3133333%, not supplied 8.88%.",
        decode_policy="Display, known language, locale script/output labels, no history, full audio <=30s.",
        scoring_policy="Native DTER plus independent corpus SpeechInsight display WER replay; do not alias metrics.",
    )
    (HERE / "catalog.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (args.cache_dir / "preparation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.publish:
        immutable_write(OUTPUT_ROOT + "/preparation.json", (args.cache_dir / "preparation.json").read_bytes())
    print(json.dumps(dict(datasets=len(catalog), recordings=result["recordings"], published=args.publish)))


if __name__ == "__main__":
    main()
