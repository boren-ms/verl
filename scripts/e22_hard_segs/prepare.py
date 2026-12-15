import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import blobfile as bf
import soundfile as sf
import yaml
from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer

ROOT = "az://orngwus2cresco/data"
OUTPUT = ROOT + "/boren/data/Training/e22_hard_segs_20261215_v1"
WORK = Path("/root/e22-hard-segs")
NORMALIZE = EnglishTextNormalizer()
RNG = random.Random(20261215)
AUDIT = {"seed": 20261215, "sources": {}, "reference_manifests": []}


def load_json(path):
    with bf.BlobFile(str(path), "r") as stream:
        return json.load(stream)


def json_rows(path):
    with bf.BlobFile(path, "rb") as raw:
        stream = gzip.GzipFile(fileobj=raw) if path.endswith(".gz") else raw
        for line in stream:
            if line.strip():
                yield json.loads(line)


def chunk(path, kind, audio=False):
    with bf.BlobFile(path, "rb") as stream:
        raw = stream.read()
    stream = io.BytesIO(raw)
    assert stream.read(len(kind)).decode().lower() == kind.lower(), path
    stream.read(4)
    rows = []
    while index_bytes := stream.read(4):
        assert int.from_bytes(index_bytes, "little") == len(rows), path
        count = int.from_bytes(stream.read(4), "little") if kind == "audios" else 1
        values = []
        for channel in range(count):
            size = int.from_bytes(stream.read(4), "little")
            offset = stream.tell()
            payload = stream.read(size)
            assert len(payload) == size
            if audio:
                info = sf.info(io.BytesIO(payload))
                values.append((f"{path}!{offset}:{size}", info.duration, info.samplerate, info.channels))
            elif kind in ("sft", "info"):
                values.append(json.loads(payload))
            else:
                values.append(payload.decode())
        rows.append(values[0])
    return rows


def grams(text):
    words = NORMALIZE(text).split()
    return {" ".join(words[index : index + 8]) for index in range(len(words) - 7)}


def row_text(row):
    return str(row.get("text") or row.get("transcript") or row.get("DisplayTranscription") or row.get("Transcription") or "")


def row_parent(row):
    return str(row.get("parent_audio_path") or row.get("UUID") or row.get("id") or row.get("audio_path"))


def reference_index():
    config_root = Path("plugins/phimm/src/recipe/phimm/config/data/val_data/openasr")
    patterns = set()
    for name in ("openen_langhit_zip", "openasr_ml_verb_langhint_zip", "openlong_seg_verb_langhint_zip"):
        data = yaml.safe_load((config_root / (name + ".yaml")).read_text())
        for entry in data:
            values = entry["jsonl_paths"]
            patterns.update(values if isinstance(values, list) else [values])
    patterns.add(ROOT + "/speech/users/ruchaofan/Evaluation/InhouseASR_2605/en-US/*/test.jsonl")
    docs = defaultdict(list)
    parents = set()
    ref_sets = Counter()
    for pattern in sorted(patterns):
        pattern = pattern.replace("${oc.env:DATA_PATH}", ROOT).replace("${data_path}", ROOT)
        paths = sorted(bf.glob(pattern)) if any(mark in pattern for mark in "*?[") else [pattern]
        if not paths:
            raise RuntimeError(f"Reference manifest missing: {pattern}")
        for path in paths:
            AUDIT["reference_manifests"].append(path)
            for row in json_rows(path):
                parent = row_parent(row)
                docs[parent].append(row_text(row))
                ref_sets[path] += 1
                for key in ("id", "UUID", "audio_path", "parent_audio_path", "WavPath"):
                    value = row.get(key)
                    for item in value if isinstance(value, list) else [value]:
                        if item is not None:
                            parents.add(str(item).split("#")[0])
        print("参考已读", pattern, len(docs), flush=True)
    index = defaultdict(set)
    for parent, texts in docs.items():
        for gram in grams(" ".join(dict.fromkeys(texts))):
            index[gram].add(parent)
    common = [gram for gram, hits in index.items() if len(hits) >= 3]
    for gram in common:
        del index[gram]
    AUDIT["reference_counts"] = dict(ref_sets)
    AUDIT["reference_documents"] = len(docs)
    AUDIT["removed_common_grams"] = len(common)
    print("参考索引完成", len(index), flush=True)
    return index, parents


def overlap(text, index):
    candidates = grams(text)
    count = sum(gram in index for gram in candidates)
    return count >= 3 and count >= len(candidates) * 0.5


def normalize_row(row, source, session, duration, audio):
    return {
        "id": str(row["id"]),
        "text": row_text(row),
        "audio_path": audio if isinstance(audio, list) else [audio],
        "audio_length": float(duration),
        "language": "English",
        "keywords": [],
        "source": source,
        "session_id": str(session),
        "locale": str(row.get("locale", "")),
        "source_manifest": str(row.get("source_manifest", "")),
    }


def sample(rows, limit):
    groups = defaultdict(list)
    for row in rows:
        groups[row["session_id"]].append(row)
    keys = sorted(groups)
    RNG.shuffle(keys)
    for values in groups.values():
        RNG.shuffle(values)
    chosen = []
    seconds = 0.0
    while keys:
        next_keys = []
        for key in keys:
            row = groups[key].pop()
            if seconds + row["audio_length"] <= limit:
                chosen.append(row)
                seconds += row["audio_length"]
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
        if limit - seconds < 3:
            break
    return chosen


def publish(name, rows, audit):
    rows.sort(key=lambda row: row["id"])
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path = WORK / (name + ".jsonl")
    path.write_bytes(raw)
    destination = OUTPUT + "/" + path.name
    if bf.exists(destination):
        with bf.BlobFile(destination, "rb") as stream:
            if stream.read() != raw:
                raise ValueError(f"Refusing to overwrite fixed candidates: {destination}")
    else:
        with bf.BlobFile(destination, "wb") as stream:
            stream.write(raw)
    audit.update(count=len(rows), hours=sum(row["audio_length"] for row in rows) / 3600,
                 sessions=len({row["session_id"] for row in rows}), sha256=hashlib.sha256(raw).hexdigest(),
                 manifest=OUTPUT + "/" + path.name)
    AUDIT["sources"][name] = audit
    (WORK / "preparation.json").write_text(json.dumps(AUDIT, ensure_ascii=False, indent=2))
    print("候选固定", name, audit, flush=True)


def prepare_quartr(index):
    path = ROOT + "/boren/data/Training/e22_accent_candidates_v1/candidates_all.jsonl"
    rows = list(json_rows(path))
    forbidden = {str(row["event_id"]) for row in rows if overlap(row_text(row), index)}
    counts = Counter()
    eligible = []
    for row in rows:
        counts["examined"] += 1
        duration = float(row["audio_length"])
        if str(row["event_id"]) in forbidden:
            counts["overlap_session"] += 1
        elif not 3 <= duration <= 60 or not NORMALIZE(row_text(row)).strip():
            counts["quality"] += 1
        else:
            row["source_manifest"] = path
            eligible.append(normalize_row(row, "quartr", row["event_id"], duration, row["audio_path"]))
    publish("quartr", sample(eligible, 54000), {**counts, "excluded_sessions": sorted(forbidden),
                                             "eligible_count": len(eligible)})


def prepare_apptek(index):
    path = ROOT + "/boren/data/Training/diarization/moe_en/full_v1/manifests/moe_apptek"
    buckets = defaultdict(list)
    counts = Counter()
    for manifest in sorted(bf.glob(path + "/part-*.jsonl.gz")):
        for row in json_rows(manifest):
            recording = row["recording_id"]
            locale = next((name for name in ("KE", "NG", "CN") if "_" + name + "_" in recording), None)
            if locale is None:
                continue
            counts["examined"] += 1
            duration = row["duration_s"]
            if row.get("speaker_count") != 1:
                counts["mixed_speaker"] += 1
            elif not 3 <= duration <= 60 or not NORMALIZE(row_text(row)).strip():
                counts["quality"] += 1
            elif overlap(row_text(row), index):
                counts["overlap_text"] += 1
            else:
                row["locale"] = locale
                row["source_manifest"] = manifest
                session = re.sub(r"_channel\d+$", "", recording)
                buckets[locale].append(normalize_row(row, "apptek", session, duration, row["audio_path"]))
        print("AppTek 已读", manifest, {key: len(value) for key, value in buckets.items()}, flush=True)
    selected = []
    for locale in ("KE", "NG", "CN"):
        selected.extend(sample(buckets[locale], 13500))
    return selected, counts


def prepare_india(index):
    root = ROOT + "/speech/am_data/en/display_data_prep_v3/long_form/r12/en-IN_AppTek_FY22H2_TRAIN-withseg/"
    paths = sorted(bf.glob(root + "*.info"))
    RNG.shuffle(paths)
    counts = Counter()
    selected = []
    seconds = 0
    with ThreadPoolExecutor(max_workers=2) as executor:
        for start in range(0, len(paths), 100):
            batch = paths[start : start + 100]
            def read_info(path):
                return path, chunk(path, "info"), chunk(path.replace(".info", ".transcription"), "transcription")
            for path, infos, texts in executor.map(read_info, batch):
                assert len(infos) == len(texts)
                for position, (info, text) in enumerate(zip(infos, texts, strict=True)):
                    counts["examined"] += 1
                    duration = float(info["duration"])
                    session = re.sub(r"_\d+_seg_.*$", "", info["filename"])
                    if not 3 <= duration <= 60 or not NORMALIZE(text).strip():
                        counts["quality"] += 1
                    elif overlap(text, index):
                        counts["overlap_text"] += 1
                    else:
                        audio = path.replace(".info", ".audio") + f":{len(infos)}:{position}"
                        row = {"id": "in_" + Path(path).stem + "_" + str(position), "text": text,
                               "locale": "IN", "source_manifest": path}
                        selected.append(normalize_row(row, "apptek", session, duration, audio))
                        seconds += duration
            print("en-IN 已读", start + len(batch), "小时", seconds / 3600, flush=True)
            if seconds >= 18000:
                break
    return sample(selected, 13500), counts


def prepare_vox(index, uri):
    if uri.startswith("az://") or Path(uri).is_file():
        with bf.BlobFile(uri, "rb") as stream:
            metadata_raw = stream.read()
    else:
        with urllib.request.urlopen(uri, timeout=90) as response:
            metadata_raw = response.read()
    (WORK / "asr_en.tsv.gz").write_bytes(metadata_raw)
    metadata = list(csv.DictReader(io.StringIO(gzip.decompress(metadata_raw).decode()), delimiter="|"))
    text_sessions = defaultdict(set)
    forbidden = set()
    for row in metadata:
        for field in ("original_text", "normed_text"):
            text = NORMALIZE(row[field])
            if text:
                text_sessions[text].add(row["session_id"])
        if row["split"] in ("dev", "test", "valid", "validation") or overlap(row["original_text"] or row["normed_text"], index):
            forbidden.add(row["session_id"])
    root = ROOT + "/speech/users/ruchaofan/phi3_asr_data/VoxPopuli/chunk_data/en/"
    chunks = load_json(root + "file_set_train.json")["fileInfo"]
    RNG.shuffle(chunks)
    eligible = []
    counts = Counter()
    seconds = 0
    for entry in chunks:
        base = root + entry["name"]
        sft = chunk(base + ".sft", "sft")
        audio = chunk(base + ".audios", "audios", audio=True)
        assert len(sft) == len(audio) == entry["count"]
        for position, (example, (ref, duration, rate, channels)) in enumerate(zip(sft, audio, strict=True)):
            counts["examined"] += 1
            messages = example[0]["messages"]
            text = " ".join(message["content"] for message in messages if message["role"] == "assistant")
            matches = text_sessions.get(NORMALIZE(text), set())
            if len(matches) != 1:
                counts["unresolved_session"] += 1
                continue
            session = next(iter(matches))
            if session in forbidden:
                counts["overlap_or_official_dev_test_session"] += 1
            elif not 3 <= duration <= 60 or channels != 1 or not NORMALIZE(text).strip():
                counts["quality"] += 1
            elif overlap(text, index):
                counts["overlap_text"] += 1
            else:
                row = {"id": "vox_" + entry["name"] + "_" + str(position), "text": text,
                       "source_manifest": base + ".sft"}
                eligible.append(normalize_row(row, "voxpopuli", session, duration, ref))
                seconds += duration
        print("VoxPopuli 已读", dict(counts), "小时", seconds / 3600, flush=True)
        if seconds >= 72000:
            break
    publish("voxpopuli", sample(eligible, 54000), {**counts, "excluded_sessions": sorted(forbidden),
             "metadata_url": uri, "metadata_sha256": hashlib.sha256(metadata_raw).hexdigest(),
             "eligible_count": len(eligible)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vox-metadata", default="https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en.tsv.gz")
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    index, parents = reference_index()
    prepare_quartr(index)
    apptek, apptek_counts = prepare_apptek(index)
    india, india_counts = prepare_india(index)
    publish("apptek", apptek + india, {"moe": dict(apptek_counts), "india": dict(india_counts),
             "locale_hours": {locale: sum(row["audio_length"] for row in apptek + india if row["locale"] == locale) / 3600
                              for locale in ("KE", "NG", "CN", "IN")}})
    prepare_vox(index, args.vox_metadata)
    with bf.BlobFile(OUTPUT + "/preparation.json", "w") as stream:
        json.dump(AUDIT, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
