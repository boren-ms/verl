import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import blobfile as bf
import soundfile as sf
import torch
from silero_vad import load_silero_vad

from recipe.phimm.tools.urgent24_commercial_noise import compare, measure
from recipe.phimm.tools.urgent24_simulate import write_json

root = Path("/tmp/urgent24_commercial")
output = root / "noise_ghost"
output.mkdir(exist_ok=True)
(output / "audio").mkdir(exist_ok=True)
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
spec_uri = "az://orngwus2cresco/data/speech/users/ruchaofan/DataSpecs/mlang_asr_data_2605/en/en_asr_ghost_words.json"
with bf.BlobFile(spec_uri) as stream:
    specification = json.load(stream)
write_json(output / "dataspec.json", specification)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
model = load_silero_vad(onnx=True)
targets = json.loads((root / "noise_official/official_statistics_weighted.json").read_text())
public = json.loads((root / "noise_official/candidate_statistics.json").read_text())
candidates_path = output / "ghost_candidate_statistics.json"
candidates = json.loads(candidates_path.read_text()) if candidates_path.exists() else []
inventory = []
digests = {row["sha256"] for row in candidates}


def load_records(uri, kind, maximum=160):
    records = []
    with bf.BlobFile(uri, "rb") as stream:
        if stream.read(len(kind)).decode().lower() != kind:
            raise ValueError("Chunk 类型不符：" + uri)
        version = int.from_bytes(stream.read(4), "little")
        while len(records) < maximum:
            index_bytes = stream.read(4)
            if not index_bytes:
                break
            index = int.from_bytes(index_bytes, "little")
            if index != len(records):
                raise ValueError("Chunk 顺序不符：" + uri)
            size = int.from_bytes(stream.read(4), "little")
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError("Chunk 长度不符：" + uri)
            records.append((index, payload))
    return version, records


for source_index, source in enumerate(specification["data_sources"]):
    manifest_uri = source["manifest_file"].replace("/datablob1/", "az://orngwus2cresco/data/speech/")
    chunk_prefix = source["chunk_path"].replace("/datablob1/", "az://orngwus2cresco/data/speech/")
    source_name = (
        "AED_8k" if source_index == 1 else "AED" if source_index == 0 else "mixkit" if source_index < 4 else "esc50"
    )
    with bf.BlobFile(manifest_uri) as stream:
        manifest = json.load(stream)
    write_json(output / f"manifest_{source_index}.json", manifest)
    entry = {
        "source_index": source_index,
        "source": source_name,
        "manifest": manifest_uri,
        "chunk_prefix": chunk_prefix,
        "manifest_fields": list(manifest),
        "chunks": len(manifest["fileInfo"]),
        "available_records": sum(row["count"] for row in manifest["fileInfo"]),
        "policy": "主人明确授权内部训练数据；不等同于公开可商用许可。",
        "selected_candidates": 0,
    }
    if source_index == 1:
        entry["excluded_reason"] = "AED_8k 不加入候选池，防止8k数据用于更高fs。"
        inventory.append(entry)
        continue
    cached = [row for row in candidates if row["source_index"] == source_index]
    if cached:
        entry["selected_candidates"] = len(cached)
        entry["cached_statistics"] = True
        inventory.append(entry)
        continue
    chunk = manifest["fileInfo"][0]
    audio_uri = chunk_prefix + chunk["name"] + ".audio"
    info_uri = chunk_prefix + chunk["name"] + ".info"
    entry["audio_uri"] = audio_uri
    try:
        audio_version, audios = load_records(audio_uri, "audio")
        if bf.exists(info_uri):
            info_version, infos = load_records(info_uri, "info")
        else:
            info_version = None
            infos = [
                (index, json.dumps({"missing_info": True, "source_chunk": chunk["name"]}).encode())
                for index, _ in audios
            ]
            entry["missing_info"] = True
        for (record_index, payload), (info_index, info_payload) in zip(audios, infos, strict=True):
            if record_index != info_index:
                raise ValueError("audio/info index 不符")
            digest = hashlib.sha256(payload).hexdigest()
            if digest in digests:
                continue
            metadata = json.loads(info_payload)
            audio_info = sf.info(io.BytesIO(payload))
            if audio_info.samplerate < 16000:
                entry["excluded_below_16k"] = entry.get("excluded_below_16k", 0) + 1
                continue
            identifier = f"ghost_{source_index}_{record_index}"
            path = output / "audio" / (identifier + ".wav")
            path.write_bytes(payload)
            record = {
                "id": identifier,
                "source": source_name,
                "source_index": source_index,
                "category": "urban",
                "local_path": str(path),
                "sha256": digest,
                "original_info": metadata,
                "audio_uri": audio_uri,
                "chunk_index": record_index,
                "sample_rate": audio_info.samplerate,
                "frames": audio_info.frames,
                "license": "CC-BY-NC-3.0" if source_name == "esc50" else "未逐条核实；主人授权内部训练数据",
                "policy": "方案 B 专用，禁止当作方案 A 商业许可证据",
            }
            candidates.append(measure(record, output, model))
            digests.add(digest)
            entry["selected_candidates"] += 1
            if len(candidates) % 20 == 0:
                print(json.dumps({"measured_ghost": len(candidates), "source": source_name}), flush=True)
        entry.update(audio_chunk_version=audio_version, info_chunk_version=info_version)
    except Exception as error:
        entry["error"] = repr(error)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    inventory.append(entry)
    write_json(output / "inventory.json", inventory)
    write_json(output / "ghost_candidate_statistics.json", candidates)
if not candidates:
    raise RuntimeError("内部六路都未能取得16k及以上音频。")
write_json(output / "candidate_statistics.json", public + candidates)
write_json(output / "official_statistics_weighted.json", targets)
write_json(output / "noise_summary.json", compare(output, targets, public + candidates))
for path in output.glob("*.json"):
    bf.copy(str(path), prefix + "noise_ghost/" + path.name, overwrite=True)
for path in output.glob("*.png"):
    bf.copy(str(path), prefix + "noise_ghost/" + path.name, overwrite=True)
print(
    json.dumps(
        {
            "complete": True,
            "ghost_candidates": len(candidates),
            "sources": dict(Counter(row["source"] for row in candidates)),
            "total_candidates": len(public + candidates),
        },
        ensure_ascii=False,
    ),
    flush=True,
)
