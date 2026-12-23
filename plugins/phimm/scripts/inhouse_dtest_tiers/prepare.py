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
"""Validate existing clips against MoE references and publish immutable parent manifests."""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import traceback
from pathlib import Path

import blobfile as bf

from recipe.phimm.data.inhouse_dtest_enus import normalize_recordings, recording_statistics

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_one(entry, root, publish, reuse_verified=False):
    cache = root / entry["tier"] / entry["data_source"]
    cache.mkdir(parents=True, exist_ok=True)
    if reuse_verified and (cache / "receipt.json").exists():
        previous = json.loads((cache / "receipt.json").read_text())
        if previous["status"] == "PUBLISHED_VERIFIED" and publish:
            for field in ("reference_manifest", "source_manifest"):
                assert previous[field]["uri"] == entry[field], f"Changed cached {field} URI"
                assert sha((cache / f"{field}.jsonl").read_bytes()) == previous[field]["sha256"]
            assert sha((cache / "parents.jsonl").read_bytes()) == previous["sha256"] == previous["published_sha256"]
            return previous
    receipt = {"data_source": entry["data_source"], "tier": entry["tier"], "manifest": entry["manifest"]}
    try:
        sources = []
        for field in ("reference_manifest", "source_manifest"):
            path = cache / f"{field}.jsonl"
            if not path.exists():
                with bf.BlobFile(entry[field], "rb") as stream:
                    raw = stream.read()
                path.write_bytes(raw)
            raw = path.read_bytes()
            sources.append([json.loads(line) for line in raw.splitlines() if line.strip()])
            receipt[field] = {"uri": entry[field], "sha256": sha(raw), "bytes": len(raw)}
        # Source scoring uses the source row locale, as in MoE/run_SI_local.py.
        reference_locales, clip_locales = [{str(r["locale"]).lower() for r in rows} for rows in sources]
        if len(reference_locales) != 1 or reference_locales != clip_locales:
            raise ValueError(f"Reference/segment locale mismatch: {reference_locales} vs {clip_locales}")
        receipt["source_locale"] = next(iter(reference_locales))
        receipt["folder_locale"] = entry["data_locale"]
        rows = normalize_recordings(
            *sources,
            domain=entry["domain"],
            source_manifest=entry["source_manifest"],
            allowed_domains={entry["domain"]},
            reference_root=entry["reference_root"],
            language=entry["language"],
            data_source=entry["data_source"],
            require_monotonic_starts=False,  # Existing clips can overlap; retain exact seg_index order.
        )
        for row in rows:
            row.update(
                locale=entry["locale"],
                data_locale=entry["data_locale"],
                tier=entry["tier"],
                suites=entry["metrics"],
                reference_manifest=entry["reference_manifest"],
            )
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        path = cache / "parents.jsonl"
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Refusing changed local manifest: {path}")
        path.write_bytes(raw)
        receipt.update(
            parents=len(rows),
            segments=sum(r["n_segments"] for r in rows),
            empty_reference_parent_ids={
                field: [r["id"] for r in rows if not r[field].strip()] for field in ("text", "entity_transcription")
            },
            sha256=sha(raw),
            local_path=str(path),
            statistics=recording_statistics(rows, sources[1]),
        )
        receipt["nonmonotonic_start_groups"] = sum(
            any(float(b["seg_start"]) < float(a["seg_start"]) for a, b in zip(group, group[1:], strict=False))
            for group in (
                sorted((c for c in sources[1] if c["UUID"] == row["id"]), key=lambda c: int(c["seg_index"]))
                for row in rows
            )
        )
        if publish:
            if bf.exists(entry["manifest"]):
                with bf.BlobFile(entry["manifest"], "rb") as stream:
                    if stream.read() != raw:
                        raise ValueError(f"Refusing changed blob manifest: {entry['manifest']}")
            else:
                with bf.BlobFile(entry["manifest"], "wb") as stream:
                    stream.write(raw)
            with bf.BlobFile(entry["manifest"], "rb") as stream:
                readback = stream.read()
            if sha(readback) != receipt["sha256"]:
                raise ValueError("Published manifest SHA256 readback differs")
            receipt["published_sha256"] = sha(readback)
        receipt["status"] = "PUBLISHED_VERIFIED" if publish else "VALIDATED_LOCAL"
    except Exception:
        receipt.update(status="FAILED", traceback=traceback.format_exc())
    (cache / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--reuse-verified", action="store_true", help="Reuse SHA256-checked local/published receipts")
    args = parser.parse_args()
    catalog_bytes = (HERE / "catalog.json").read_bytes()
    catalog = json.loads(catalog_bytes)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    receipts = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(prepare_one, e, args.cache_dir, args.publish, args.reuse_verified)
            for e in catalog["datasets"]
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            receipts.append(result)
            print(json.dumps({k: result[k] for k in ("data_source", "status")}), flush=True)
            inventory = dict(
                catalog_sha256=sha(catalog_bytes),
                actual_processing_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                expected_datasets=len(catalog["datasets"]),
                datasets=sorted(receipts, key=lambda x: x["data_source"]),
            )
            temp = args.cache_dir / "inventory.json.tmp"
            temp.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n")
            temp.replace(args.cache_dir / "inventory.json")
    failures = [r for r in receipts if r["status"] == "FAILED"]
    print(f"Validated {len(receipts) - len(failures)}/{len(receipts)} datasets", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
