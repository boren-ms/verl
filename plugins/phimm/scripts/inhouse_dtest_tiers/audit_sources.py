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
"""Compare Orange references to exact Corp snapshots and MoE TxFlow identities."""

import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path

import blobfile as bf

HERE = Path(__file__).resolve().parent
AUDIT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/dtest_tiers_sourceaudit_20261203"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def audit_one(entry, root):
    directory = root / entry["data_source"]
    directory.mkdir(exist_ok=True, parents=True)
    base = AUDIT_ROOT + "/" + entry["data_locale"] + "/" + entry["domain"]
    reference_uri = entry.get("corp_reference_snapshot_uri", base + "/test.jsonl")
    identity_uri = entry.get("corp_identity_snapshot_uri", base + "/txflow_id.txt")
    proof = dict(data_source=entry["data_source"], corp_snapshot_uri=reference_uri)
    try:
        raw = bf.BlobFile(reference_uri, "rb").read()
        identity = bf.BlobFile(identity_uri, "rb").read()
        (directory / "corp_test.jsonl").write_bytes(raw)
        (directory / "corp_txflow_id.txt").write_bytes(identity)
        proof.update(
            corp_sha256=sha(raw),
            corp_reference_bytes=len(raw),
            # MoE labels this column estimated_jsonl_bytes; it is not an
            # immutable version ID. Identity and exact references below are.
            moe_estimated_reference_bytes=entry.get(
                "estimated_corp_reference_bytes", entry.get("expected_corp_reference_bytes")
            ),
        )
        if "corp_snapshot_sha256" in entry:
            assert sha(raw) == entry["corp_snapshot_sha256"], "Pinned Corp snapshot changed"
        # A manifest can differ only in rewritten audio paths. Compare both
        # original reference strings and every parent ID, never normalized text.
        orange_raw = bf.BlobFile(entry["reference_manifest"], "rb").read()
        expected = [json.loads(line) for line in raw.splitlines() if line.strip()]
        orange = [json.loads(line) for line in orange_raw.splitlines() if line.strip()]
        expected_ids = {row["UUID"] for row in expected}
        assert len(expected_ids) == len(expected) and len(orange) == len(expected)
        txflow_ids = set(re.findall(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", identity.decode().lower()))
        assert txflow_ids == {entry["txflow_id"].lower()}, "TxFlow identity differs"
        indexed = {row["UUID"]: row for row in orange}
        assert set(indexed) == expected_ids
        for parent in expected:
            actual = indexed[parent["UUID"]]
            for key in ("Transcription", "DisplayTranscription", "locale"):
                assert actual[key] == parent[key], (parent["UUID"], f"Changed {key}")
            assert Path(actual["WavPath"]).name == Path(parent["WavPath"]).name
        proof.update(
            status="VERIFIED",
            parents=len(expected),
            corp_sha256=sha(raw),
            orange_sha256=sha(orange_raw),
            txflow_id=entry["txflow_id"],
            txflow_sha256=sha(identity),
            byte_difference_explained_by_path_or_formatting=raw != orange_raw,
        )
    except Exception:
        import traceback

        proof.update(status="FAILED", traceback=traceback.format_exc())
    (directory / "receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--tier", choices=[f"Tier{i}" for i in range(1, 5)])
    args = parser.parse_args()
    catalog = json.loads((HERE / "catalog.json").read_text())
    selected = [d for d in catalog["datasets"] if args.tier is None or d["tier"] == args.tier]
    root = args.run_root / "source_audits"
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        results = list(executor.map(lambda d: audit_one(d, root), selected))
    output = "source_audit.json" if args.tier is None else f"source_audit_{args.tier.lower()}.json"
    (args.run_root / output).write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"Verified {sum(r['status'] == 'VERIFIED' for r in results)}/{len(results)} exact source identities/references"
    )
    if any(r["status"] != "VERIFIED" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
