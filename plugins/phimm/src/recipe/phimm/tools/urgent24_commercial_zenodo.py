"""Read selected officially licensed FSD50K members without downloading split archives."""

import argparse
import concurrent.futures
import hashlib
import json
import struct
import time
import zlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def parse_directory(payload):
    members = []
    position = 0
    while position < len(payload):
        fields = struct.unpack_from("<4s6H3I5H2I", payload, position)
        if fields[0] != b"PK\x01\x02":
            raise ValueError("Invalid central directory signature")
        name_size, extra_size, comment_size = fields[10:13]
        name = payload[position + 46 : position + 46 + name_size].decode("utf-8")
        members.append(
            dict(
                name=name,
                flags=fields[3],
                method=fields[4],
                crc32=fields[7],
                compressed_size=fields[8],
                size=fields[9],
                disk=fields[13],
                offset=fields[16],
            )
        )
        position += 46 + name_size + extra_size + comment_size
    return members


def member_payload(payload, member):
    fields = struct.unpack_from("<4s5H3I2H", payload)
    if fields[0] != b"PK\x03\x04" or fields[2] & 1:
        raise ValueError("Invalid or encrypted local member")
    name_size, extra_size = fields[9:11]
    if payload[30 : 30 + name_size].decode("utf-8") != member["name"]:
        raise ValueError("Local and central member names differ")
    if fields[3] != member["method"]:
        raise ValueError("Local and central compression methods differ")
    start = 30 + name_size + extra_size
    compressed = payload[start : start + member["compressed_size"]]
    if len(compressed) != member["compressed_size"]:
        raise ValueError("Truncated compressed member")
    return compressed


def decode_member(compressed, member):
    if member["method"] == 8:
        payload = zlib.decompress(compressed, -15)
    elif member["method"] == 0:
        payload = compressed
    else:
        raise ValueError("Unsupported compression method")
    if len(payload) != member["size"] or zlib.crc32(payload) != member["crc32"]:
        raise ValueError("Official member CRC32 or length mismatch")
    return payload


def request_range(filename, start, end):
    import requests

    url = f"https://zenodo.org/records/4060432/files/{filename}?download=1"
    expected = f"bytes {start}-{end}/"
    for attempt in range(3):
        try:
            response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 60))
            response.raise_for_status()
            if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise ValueError("Server did not return the exact requested byte range")
            if len(response.content) != end - start + 1:
                raise ValueError("Truncated HTTP range")
            return response.content
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def prepare(args):
    import csv

    from recipe.phimm.tools.urgent24_commercial import audit_fsd, select_candidates

    root = args.root
    official = root / "licenses" / "fsd50k_official"
    files = {row["key"]: row for row in json.loads((official / "zenodo_files.json").read_text())}
    for filename in ["FSD50K.metadata.zip", "FSD50K.doc.zip", "FSD50K.ground_truth.zip"]:
        payload = (root / filename).read_bytes()
        if (
            len(payload) != files[filename]["size"]
            or "md5:" + hashlib.md5(payload).hexdigest() != files[filename]["checksum"]
        ):
            raise ValueError("Official metadata ZIP MD5 or length mismatch")
    audit = audit_fsd(
        [official / "FSD50K.metadata" / f"{split}_clips_info_FSD50K.json" for split in ["dev", "eval"]],
        [official / "FSD50K.ground_truth" / f"{split}.csv" for split in ["dev", "eval"]],
    )
    candidates = select_candidates(audit)["clips"]
    splits = {}
    for split in ["dev", "eval"]:
        with (official / "FSD50K.ground_truth" / f"{split}.csv").open() as stream:
            splits.update({row["fname"]: split for row in csv.DictReader(stream)})
    directories = {}
    for split in ["dev", "eval"]:
        filename = f"FSD50K.{split}_audio.zip"
        tail = (root / (filename + ".tail")).read_bytes()
        end = struct.unpack_from("<4s4H2LH", tail, tail.rfind(b"PK\x05\x06"))
        directory = request_range(filename, end[6], end[6] + end[5] - 1)
        (root / (filename + ".directory")).write_bytes(directory)
        directories[split] = {row["name"]: row for row in parse_directory(directory)}
    for record in candidates:
        split = splits[record["id"]]
        record.update(
            split=split,
            member=directories[split][f"FSD50K.{split}_audio/{record['id']}.wav"],
            license_evidence="Zenodo 4060432 official clips_info metadata; MD5 verified",
        )
    result = {"clips": candidates, "files": files, "record": "4060432", "audio_identity_pending": True}
    (root / "zenodo_candidates.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "candidates": len(candidates),
                "central_directory_members": {key: len(value) for key, value in directories.items()},
            }
        )
    )


def relay(args):
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import ContainerClient

    manifest = json.loads((args.root / "zenodo_candidates.json").read_text())
    receipt = args.root / "zenodo_relay.jsonl"
    previous = [json.loads(line) for line in receipt.read_text().splitlines()] if receipt.exists() else []
    completed = {row["id"] for row in previous if row.get("transferred")}
    credential = DefaultAzureCredential()
    client = ContainerClient("https://orngwus2cresco.blob.core.windows.net", "data", credential=credential)

    def transfer(record):
        member = record["member"]
        split = record["split"]
        disk = member["disk"]
        disk_count = 6 if split == "dev" else 2
        filename = f"FSD50K.{split}_audio." + ("zip" if disk == disk_count - 1 else f"z{disk + 1:02d}")
        remaining = member["compressed_size"] + 30 + len(member["name"].encode()) + 4096
        offset = member["offset"]
        buffers = []
        ranges = []
        while remaining:
            size = manifest["files"][filename]["size"]
            length = min(remaining, size - offset)
            buffers.append(request_range(filename, offset, offset + length - 1))
            ranges.append({"archive": filename, "start": offset, "length": length})
            remaining -= length
            disk += 1
            filename = f"FSD50K.{split}_audio." + ("zip" if disk == disk_count - 1 else f"z{disk + 1:02d}")
            offset = 0
        compressed = member_payload(b"".join(buffers), member)
        target = f"boren/data/verl/urgent24_sim/commercial/zenodo/compressed/{record['id']}.bin"
        client.get_blob_client(target).upload_blob(compressed, overwrite=True, max_concurrency=1)
        return {
            **record,
            "compressed_blob": "az://orngwus2cresco/data/" + target,
            "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
            "ranges": ranges,
            "transferred": True,
            "approved_for_use": False,
            "time_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        }

    pending = iter(row for row in manifest["clips"] if row["id"] not in completed)
    with receipt.open("a") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        running = {executor.submit(transfer, record) for record in [next(pending, None), next(pending, None)] if record}
        while running:
            finished, running = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(json.dumps({"id": result["id"], "transferred": True}), flush=True)
                record = next(pending, None)
                if record:
                    running.add(executor.submit(transfer, record))


def materialize(args):
    import blobfile

    from recipe.phimm.tools.urgent24_commercial import license_tier

    records = []
    args.root.mkdir(exist_ok=True, parents=True)
    for line in args.receipts.read_text().splitlines():
        record = json.loads(line)
        if license_tier(record["license"]) != "A" or not record["uploader"]:
            raise ValueError("A-tier per-clip license and attribution are required")
        with blobfile.BlobFile(record["compressed_blob"], "rb") as stream:
            compressed = stream.read()
        if hashlib.sha256(compressed).hexdigest() != record["compressed_sha256"]:
            raise ValueError("Compressed relay SHA256 mismatch")
        payload = decode_member(compressed, record["member"])
        target = args.root / f"{record['id']}.wav"
        target.write_bytes(payload)
        record.update(
            path=str(target),
            sha256=hashlib.sha256(payload).hexdigest(),
            approved_for_use=True,
            identity="Official split-ZIP central directory CRC32 and uncompressed byte length verified",
        )
        records.append(record)
    (args.root / "manifest.json").write_text(json.dumps({"clips": records}, ensure_ascii=False, indent=2))
    attribution = ["# FSD50K CC BY 署名清单", "", "FSD50K：Eduardo Fonseca et al.；数据集许可 CC BY 4.0。", ""]
    for record in records:
        if "/licenses/by/" in record["license"]:
            attribution.append(
                f"- {record['id']}: {record['title']} — {record['uploader']}; "
                f"{record['source']}; {record['license']}；原始 FSD50K WAV 未修改；"
                "模拟会进行重采样、裁剪、增益和混音。"
            )
    (args.root / "ATTRIBUTION.md").write_text("\n".join(attribution) + "\n")
    print(json.dumps({"verified": len(records)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "relay", "materialize"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "relay": relay, "materialize": materialize}[args.action](args)


if __name__ == "__main__":
    main()
