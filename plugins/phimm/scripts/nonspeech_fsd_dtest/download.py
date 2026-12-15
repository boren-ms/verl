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
"""Download or list Azure blobs with a cached container SAS.

The cache is a JSON object keyed by container URL
(``https://<account>.blob.core.windows.net/<container>``) whose values carry
``sas`` and optionally ``expiry_utc``. The SAS signature is never printed.
Containers missing from the cache fail instead of triggering a login.

  python download.py get <blob url> <output path>
  python download.py ls <container url> <prefix> [--delimiter /] [--sizes]
"""

import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_CACHE = Path(os.path.expanduser("~/.sas/azure_blob_sas_cache.json"))


def load_cache(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_sas(cache, url):
    for container, entry in cache.items():
        if url == container or url.startswith(container.rstrip("/") + "/"):
            return container, entry["sas"].lstrip("?"), entry.get("expiry_utc", "")
    sys.exit(f"NO_CACHED_SAS for {url.split('?')[0]}")


def get(cache, url, out):
    _, sas, expiry = find_sas(cache, url)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url + "?" + sas, timeout=120) as r, open(out, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except Exception as e:  # never echo the signed URL
        sys.exit(f"FAIL {out}: {getattr(e, 'code', type(e).__name__)}")
    print(f"ok {out} (sas expires {expiry})")


def ls(cache, url, prefix, delimiter, sizes):
    container, sas, _ = find_sas(cache, url)
    marker, total, count = "", 0, 0
    while True:
        query = f"{container}?restype=container&comp=list&prefix={urllib.parse.quote(prefix)}"
        if delimiter:
            query += f"&delimiter={urllib.parse.quote(delimiter)}"
        if marker:
            query += f"&marker={urllib.parse.quote(marker)}"
        with urllib.request.urlopen(query + "&" + sas, timeout=120) as r:
            xml = r.read().decode()
        for blob in re.findall(r"<Blob>(.*?)</Blob>", xml, re.S):
            name = re.search(r"<Name>([^<]*)</Name>", blob)[1]
            size = int((re.search(r"<Content-Length>(\d+)</Content-Length>", blob) or [0, 0])[1])
            total += size
            count += 1
            print(f"{size}\t{name}" if sizes else name)
        for name in re.findall(r"<BlobPrefix>\s*<Name>([^<]*)</Name>", xml):
            print(name)
        marker = (re.findall(r"<NextMarker>([^<]*)</NextMarker>", xml) or [""])[0]
        if not marker:
            break
    if sizes:
        print(f"# {count} blobs, {total} bytes", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sas-cache", type=Path, default=DEFAULT_CACHE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get")
    g.add_argument("url")
    g.add_argument("out")
    lp = sub.add_parser("ls")
    lp.add_argument("url", help="container URL")
    lp.add_argument("prefix")
    lp.add_argument("--delimiter", default="")
    lp.add_argument("--sizes", action="store_true")
    args = ap.parse_args()
    cache = load_cache(args.sas_cache)
    if args.cmd == "get":
        get(cache, args.url, args.out)
    else:
        ls(cache, args.url, args.prefix, args.delimiter, args.sizes)


if __name__ == "__main__":
    main()
