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

"""Bounded offset indexes for sample reads; never cache decoded audio chunks."""

import os
from functools import lru_cache

import blobfile as bf

from recipe.phimm.data.chunk import parse_data, resolve_path
from verl.audio_cache import localize_audio_source


def _uint(stream, width=4):
    value = stream.read(width)
    if len(value) != width:
        raise ValueError("Truncated chunk header")
    return int.from_bytes(value, "little")


@lru_cache(maxsize=32)
def _offsets(path, count, kind, identity):
    offsets = []
    with bf.BlobFile(path, "rb") as stream:
        if stream.read(len(kind)).decode().lower() != kind.lower():
            raise ValueError(f"Chunk type mismatch: {path}")
        _uint(stream)  # version, as in the original sample reader
        for index in range(count):
            if _uint(stream) != index:
                raise ValueError(f"Corrupted chunk index {index}: {path}")
            entries = []
            if kind.lower() == "audios":
                for _ in range(_uint(stream)):
                    size = _uint(stream)
                    entries.append((stream.tell(), size))
                    stream.seek(size, 1)
            else:
                size = _uint(stream)
                if kind.lower() == "label":
                    size = _uint(stream, 2)
                entries.append((stream.tell(), size))
                stream.seek(size, 1)
            if stream.tell() > identity[2]:
                raise ValueError(f"Truncated chunk payload: {path}")
            offsets.append(tuple(entries))
    return tuple(offsets)


def _chunk_offsets(path, count):
    path = localize_audio_source(path)
    kind = path.rsplit(".", 1)[-1]
    if "://" in path:
        stat = bf.stat(path)
        identity = (stat.version, stat.mtime, stat.size, stat.md5)
    else:
        stat = os.stat(path)
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return path, kind, _offsets(path, count, kind, identity)


def chunk_audio_byte_references(path, count):
    """Index a chunk once and return sample-level byte locators for metadata."""
    source = resolve_path(path)
    _, kind, offsets = _chunk_offsets(source, int(count))
    if kind.lower() not in ("audio", "audios"):
        raise ValueError(f"Not an audio chunk: {path}")
    references = []
    for entries in offsets:
        # Native load_raw_audio uses the first audio of an audios record.
        if not entries:
            raise ValueError(f"Empty audio record in chunk: {path}")
        offset, size = entries[0]
        if size <= 0:
            raise ValueError(f"Empty audio payload in chunk: {path}")
        references.append(f"{source}!{offset}:{size}")
    return references


def load_chunk_sample_indexed(spec):
    """Return the same record as load_chunk_sample using a cached byte index."""
    path, count, index = resolve_path(spec).rsplit(":", 2)
    count, index = int(count), int(index)
    if not 0 <= index < count:
        raise ValueError(f"Chunk index out of range: {spec}")
    path, kind, offsets = _chunk_offsets(path, count)
    entries = offsets[index]
    values = []
    with bf.BlobFile(path, "rb") as stream:
        for offset, size in entries:
            stream.seek(offset)
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError(f"Truncated chunk payload: {path}")
            values.append(parse_data(payload, "audio" if kind.lower() == "audios" else kind))
    return values if kind.lower() == "audios" else values[0]
