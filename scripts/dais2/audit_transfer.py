# Copyright 2026 Individual Contributor: Bo Ren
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

"""Inventory local files and verify every Azure destination before deleting staging data."""

import argparse
import base64
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def inventory(root):
    """Compute source digests in bounded memory, rejecting external symbolic links."""
    rows = []
    for source in sorted(root.rglob("*")):
        if source.is_symlink():
            raise ValueError(f"symbolic link in materialized source: {source.relative_to(root)}")
        if not source.is_file():
            continue
        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        with source.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                sha256.update(block)
                md5.update(block)
        rows.append(
            {
                "path": source.relative_to(root).as_posix(),
                "size": source.stat().st_size,
                "sha256": sha256.hexdigest(),
                "md5_base64": base64.b64encode(md5.digest()).decode(),
            }
        )
    if not rows:
        raise ValueError("source directory is empty")
    return {"files": rows, "total_bytes": sum(row["size"] for row in rows)}


def compare(local, remote, prefix):
    """Require exact path coverage, size equality, and MD5 equality when supplied."""
    prefix = prefix.rstrip("/") + "/"
    observed = {row["name"][len(prefix) :]: row for row in remote if row["name"].startswith(prefix)}
    expected = {row["path"]: row for row in local["files"]}
    if observed.keys() != expected.keys():
        raise ValueError(
            f"blob coverage differs: missing={sorted(expected.keys() - observed.keys())}, "
            f"extra={sorted(observed.keys() - expected.keys())}"
        )
    md5_verified = 0
    for relative, row in expected.items():
        properties = observed[relative]["properties"]
        if properties["contentLength"] != row["size"]:
            raise ValueError(f"blob size differs: {relative}")
        digest = (properties.get("contentSettings") or {}).get("contentMd5")
        if digest:
            if digest != row["md5_base64"]:
                raise ValueError(f"blob MD5 differs: {relative}")
            md5_verified += 1
    return {
        "verified_files": len(expected),
        "size_verified_files": len(expected),
        "md5_verified_files": md5_verified,
        "verified_bytes": local["total_bytes"],
        "verified_at_pst": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def main():
    """List Azure blobs through the existing login, never a credential in arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--account")
    parser.add_argument("--container", default="data")
    parser.add_argument("--prefix")
    parser.add_argument("--verification-output", type=Path)
    args = parser.parse_args()
    if args.source:
        local = inventory(args.source)
        args.inventory.parent.mkdir(parents=True, exist_ok=True)
        args.inventory.write_text(json.dumps(local, indent=2) + "\n")
        args.inventory.with_suffix(".sha256").write_text(
            "".join("{}  {}\n".format(row["sha256"], row["path"]) for row in local["files"])
        )
    else:
        local = json.loads(args.inventory.read_text())
    if args.verification_output:
        if not args.account or not args.prefix:
            parser.error("--account and --prefix are required for verification")
        command = [
            "az",
            "storage",
            "blob",
            "list",
            "--account-name",
            args.account,
            "--container-name",
            args.container,
            "--prefix",
            args.prefix.rstrip("/") + "/",
            "--auth-mode",
            "login",
            "--num-results",
            "*",
            "--output",
            "json",
            "--only-show-errors",
        ]
        remote = json.loads(subprocess.check_output(command, text=True))
        result = compare(local, remote, args.prefix)
        args.verification_output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
