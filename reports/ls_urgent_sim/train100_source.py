"""从固定LibriSpeech镜像只读id/text列，补齐完整母体并归档抽样缺失原音频。"""

import argparse
import gzip
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf
import pyarrow.parquet as pq
import requests

from reports.ls_urgent_sim.train100 import COUNT, POPULATION, PREFIX, SAMPLE_SEED, SIM_SEED, quotas, select_rows

REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
ROOT = Path("/tmp/ls_urgent_sim/train_100step_source")
RAW = "az://orngwus2cresco/data/boren/data/LibriSpeech/"


class HTTPRanges(io.RawIOBase):
    """复用已解析URL，仅按Parquet列范围读取；不下载audio列。"""

    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0 if whence == 0 else self.position if whence == 1 else self.size) + offset
        return self.position

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        response = self.session.get(
            self.url, headers={"Range": f"bytes={self.position}-{self.position + size - 1}"}, timeout=(15, 60)
        )
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != size:
            raise ValueError("HTTP Range长度或状态不符")
        self.url = response.url
        self.position += size
        return response.content

    def close(self):
        self.session.close()
        super().close()


def shard(item):
    path, size = item
    cache = ROOT / (path.replace("/", "_") + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    url = f"https://huggingface.co/datasets/openslr/librispeech_asr/resolve/{REVISION}/{path}"
    for attempt in range(3):
        try:
            with HTTPRanges(url, size) as stream:
                rows = pq.ParquetFile(stream).read(columns=["id", "text"]).to_pylist()
            cache.write_text(json.dumps(rows))
            print("母体metadata", path, len(rows), flush=True)
            return rows
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        f"https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/{REVISION}",
        params={"recursive": "true", "limit": 1000},
        timeout=60,
    )
    response.raise_for_status()
    paths = sorted(
        (row["path"], row["size"])
        for row in response.json()
        if row["path"].startswith("all/train.") and row["path"].endswith(".parquet")
    )
    rows = []
    offsets = {split: 0 for split in POPULATION}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for (path, _), records in zip(paths, executor.map(shard, paths), strict=True):
            split = path.split("/")[1].replace(".", "-")
            for record in records:
                identifier = record["id"]
                speaker, chapter = identifier.split("-")[:2]
                rows.append(
                    {
                        **record,
                        "ls_split": split,
                        "sampling_rate": 16000,
                        "audio_path": RAW + f"{split}/{speaker}/{chapter}/{identifier}.flac",
                        "hf_revision": REVISION,
                        "hf_split": path.split("/")[1],
                        "hf_row_offset": offsets[split],
                    }
                )
                offsets[split] += 1
    selected = select_rows(rows, COUNT, SAMPLE_SEED, POPULATION)
    inventory = ROOT / "population.jsonl"
    inventory.write_text("".join(json.dumps(row) + "\n" for row in rows))
    known_source = ROOT / "existing_ids.json.gz"
    if not known_source.exists():
        temporary = known_source.with_suffix(".download")
        bf.copy(PREFIX + "/existing_ids.json.gz", str(temporary))
        temporary.replace(known_source)
    existing = json.loads(gzip.decompress(known_source.read_bytes()))
    known = set(existing["ids"])
    if len(known) != len(existing["ids"]) or not known <= {row["id"] for row in rows}:
        raise ValueError("已有原始音频索引重复或超出完整母体")
    supplemented = []
    for row in selected:
        if row["id"] in known:
            continue
        response = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={
                "dataset": "openslr/librispeech_asr",
                "config": "all",
                "split": row["hf_split"],
                "offset": row["hf_row_offset"],
                "length": 1,
            },
            timeout=60,
        )
        response.raise_for_status()
        detail = response.json()["rows"][0]["row"]
        if detail["id"] != row["id"] or detail["text"] != row["text"]:
            raise ValueError("镜像逐句id/text不一致")
        response = requests.get(detail["audio"][0]["src"], timeout=120)
        response.raise_for_status()
        audio = ROOT / (row["id"] + ".flac")
        audio.write_bytes(response.content)
        import soundfile as sf

        info = sf.info(audio)
        if info.samplerate != 16000 or info.channels != 1:
            raise ValueError("补齐原始音频不是16k mono")
        row["original_raw_blob"] = row["audio_path"]
        row["audio_path"] = PREFIX + "/original_missing/" + audio.name
        bf.copy(str(audio), row["audio_path"], overwrite=True)
        supplemented.append(
            {
                "id": row["id"],
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "frames": info.frames,
                "source_revision": REVISION,
            }
        )
        print("补齐入选原始FLAC", row["id"], info.duration, flush=True)
    selected_path = ROOT / "selected.jsonl"
    selected_path.write_text("".join(json.dumps(row) + "\n" for row in selected))
    receipt = {
        "population": POPULATION,
        "population_total": len(rows),
        "selected": quotas(COUNT, POPULATION),
        "count": COUNT,
        "sample_seed": SAMPLE_SEED,
        "simulation_seed": SIM_SEED,
        "source_revision": REVISION,
        "source": "openslr/librispeech_asr all，固定镜像，仅读id/text列",
        "existing_raw_count": len(known),
        "existing_index_sha256": hashlib.sha256(known_source.read_bytes()).hexdigest(),
        "existing_tsv_source_sha256": existing["source_sha256"],
        "supplemented_selected_originals": supplemented,
        "population_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "selected_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
        "selection": "分层内按SHA256(seed\\0split\\0id)排序取前n，最大余数分配配额",
    }
    (ROOT / "selection.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    (ROOT / "population.jsonl.gz").write_bytes(gzip.compress(inventory.read_bytes()))
    publish()


def publish():
    bf.configure(azure_write_chunk_size=1024 * 1024, read_timeout=120, retry_limit=5)
    receipt = json.loads((ROOT / "selection.json").read_text())
    selected = (ROOT / "selected.jsonl").read_bytes()
    if hashlib.sha256(selected).hexdigest() != receipt["selected_sha256"] or len(selected.splitlines()) != COUNT:
        raise ValueError("发布前抽样清单SHA256或条数不同")
    for name in ("selected.jsonl", "selection.json", "population.jsonl.gz"):
        bf.copy(str(ROOT / name), PREFIX + "/" + name, overwrite=True)
        print("母体归档已上传", name, flush=True)
    print("TRAIN100_SOURCE_COMPLETE=" + json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("all", "archive"), default="all")
    if parser.parse_args().action == "archive":
        publish()
    else:
        main()
