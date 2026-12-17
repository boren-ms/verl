"""Relay licensed public previews in memory; no local audio decoding or disk cache."""

import argparse
import concurrent.futures
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobClient

from recipe.phimm.tools.urgent24_commercial import parse_freesound_page


def read_public(url, maximum, redirects=False):
    with requests.get(url, timeout=(15, 45), stream=True, allow_redirects=redirects) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("原站响应不是完整的 HTTP 200")
        if urlparse(response.url).hostname not in {"freesound.org", "cdn.freesound.org"}:
            raise ValueError("原站跳转到未批准域名")
        payload = bytearray()
        for chunk in response.iter_content(64 * 1024):
            if len(payload) + len(chunk) > maximum:
                raise ValueError("原站响应超过预注册内存上限")
            payload.extend(chunk)
    return bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    destination = urlparse(args.prefix.rstrip("/") + "/")
    if destination.scheme != "az" or not destination.netloc:
        raise ValueError("目的地必须是授权的 Azure prefix")
    credential = DefaultAzureCredential()
    completed = set()
    if args.receipts.exists():
        completed = {json.loads(line)["id"] for line in args.receipts.read_text().splitlines()}
    clips = json.loads(args.candidates.read_text())["clips"]

    def upload(relative, payload):
        target = destination.path + relative
        digest = hashlib.sha256(payload).hexdigest()
        with BlobClient.from_blob_url(
            f"https://{destination.netloc}.blob.core.windows.net{target}", credential=credential
        ) as client:
            client.upload_blob(payload, overwrite=True, metadata={"sha256": digest}, max_concurrency=1)
        return {"blob": args.prefix.rstrip("/") + "/" + relative, "sha256": digest, "size": len(payload)}

    def transfer(record):
        time.sleep(0.5)
        identifier = record["id"]
        result = {"id": identifier, "category": record["category"], "approved_for_use": False}
        try:
            page = read_public(f"https://freesound.org/s/{identifier}/", 2 * 1024 * 1024, redirects=True)
            info = parse_freesound_page(page.decode("utf-8"), identifier, record["uploader"])
            if urlparse(info["license"]).path.rstrip("/") != urlparse(record["license"]).path.rstrip("/"):
                raise ValueError("原页当前许可与发现元数据不符，需单独复核")
            page_receipt = upload(f"licenses/freesound/{identifier}.html", page)
            preview = read_public(info["preview_url"], 16 * 1024 * 1024)
            audio_receipt = upload(f"noise/freesound_{identifier}.ogg", preview)
            result.update(
                **info,
                approved_for_use=True,
                original_page=page_receipt,
                audio=audio_receipt,
                discovery_license=record["license"],
                labels=record["labels"],
                retrieved_at_pst=datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
            )
        except Exception as error:
            result["rejection"] = f"{type(error).__name__}: {error}"
            response = getattr(error, "response", None)
            result["http_status"] = response.status_code if response is not None else None
        return result

    args.receipts.parent.mkdir(parents=True, exist_ok=True)
    pending = [record for record in clips if record["id"] not in completed]
    pending = iter(pending)
    denied = 0
    stop_reason = None
    number = 0
    with args.receipts.open("a") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        running = {executor.submit(transfer, record) for record in [next(pending, None), next(pending, None)] if record}
        while running:
            finished, running = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                number += 1
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(json.dumps({"completed": number, **result}, ensure_ascii=False), flush=True)
                denied = denied + 1 if result.get("http_status") == 403 else 0
                if denied >= 5:
                    stop_reason = "原站连续返回 5 次 HTTP 403，停止请求，需人工确认可访问来源"
                if stop_reason is None:
                    record = next(pending, None)
                    if record is not None:
                        running.add(executor.submit(transfer, record))
    credential.close()
    if stop_reason:
        print(json.dumps({"stopped": stop_reason}, ensure_ascii=False), flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
