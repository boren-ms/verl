import csv
import hashlib
import io
import json
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import blobfile as bf

from scripts.e22_hard_segs.bridge_audit import BASELINE, NORMALIZE, detail, reference_key
from scripts.e22_hard_segs.analyze import rows
from scripts.e22_hard_segs.bridge_run import PUBLISH, WORK, publish


def grams(text):
    words = NORMALIZE(text).split()
    return {" ".join(words[position:position + 8]) for position in range(len(words) - 7)}


def main():
    with bf.BlobFile(PUBLISH + "earnings22-official-metadata.csv", "rb") as stream:
        metadata_raw = stream.read()
    metadata = list(csv.DictReader(io.StringIO(metadata_raw.decode("utf-8-sig"))))
    cache = WORK / "official-nlp"
    cache.mkdir(exist_ok=True)
    index = defaultdict(set)
    reference_gram_counts = {}
    for row in rows(BASELINE + "earnings22/0.jsonl"):
        info = detail(row)
        key = reference_key(info)
        reference_grams = grams(info["reward_model"]["ground_truth"])
        reference_gram_counts[key] = len(reference_grams)
        for gram in reference_grams:
            index[gram].add(key)
    index = {gram: next(iter(keys)) for gram, keys in index.items() if len(keys) == 1}

    def download(row):
        identifier = row["File ID"]
        path = cache / (identifier + ".nlp")
        uri = "https://raw.githubusercontent.com/revdotcom/speech-datasets/main/earnings22/transcripts/nlp_references/" + urllib.parse.quote(identifier + ".nlp")
        if not path.exists():
            with urllib.request.urlopen(uri, timeout=30) as response:
                path.write_bytes(response.read())
        raw = path.read_bytes()
        tokens = [record["token"] for record in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="|")]
        original_grams = grams(" ".join(tokens))
        hits = Counter(index[gram] for gram in original_grams if gram in index)
        ranked = hits.most_common(2)
        assert ranked, (identifier, "没有唯一文本gram命中")
        key, count = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0
        assert count >= 100 and count >= 10 * max(second, 1), (identifier, ranked)
        assert count / len(original_grams) >= .25 and count / reference_gram_counts[key] >= .25
        return key, {"file_id": identifier, "country_by_ticker": row["Country by Ticker"],
                     "un_defined_region": row["UN Defined"], "original_nlp_url": uri,
                     "original_nlp_sha256": hashlib.sha256(raw).hexdigest(), "matching_unique_8grams": count,
                     "original_8grams": len(original_grams), "internal_reference_8grams": reference_gram_counts[key],
                     "second_best_8gram_hits": second}

    first = download(metadata[0])
    with ThreadPoolExecutor(max_workers=2) as executor:
        matches = [first, *executor.map(download, metadata[1:])]
    mapping = dict(matches)
    assert len(mapping) == len(matches) == len(metadata) == len(reference_gram_counts) == 125
    output = {"metadata_sha256": hashlib.sha256(metadata_raw).hexdigest(), "parents": len(mapping),
              "method_zh": "内部HF分片丢失原File ID；远程读取官方nlp token，以跨场唯一8gram双向覆盖及次优分离阈值恢复一一对应，不凭国家或公司名猜测。",
              "semantics_zh": "Country by Ticker/UN Defined仅作公司地区代理，不是speaker口音或母语。",
              "mapping": mapping}
    path = WORK / "company-mapping.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    publish(path)
    print("官方公司地区映射完成", len(mapping), flush=True)


if __name__ == "__main__":
    main()
