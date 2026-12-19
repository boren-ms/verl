"""Byte references to encoded audio payloads inside audio/audios chunks."""

import functools
import io
import re
import struct
from contextlib import contextmanager
from dataclasses import dataclass

_REFERENCE = re.compile(r"(.+\.audios?)!(\d+):([1-9]\d*)", re.IGNORECASE)


def split_chunk_audio_source(source: str) -> tuple[str, int, int] | None:
    """Parse ``chunk.audio!byte_offset:byte_length`` without time selectors."""
    match = _REFERENCE.fullmatch(source)
    if match:
        return match[1], int(match[2]), int(match[3])
    if re.search(r"\.audios?!", source, re.IGNORECASE):
        raise ValueError(f"Invalid chunk byte reference: {source!r}")
    return None


def read_chunk_audio(source: str) -> bytes:
    """Read an encoded payload with a bounded range request or local seek."""
    import blobfile as bf

    from verl.audio_cache import resolve_audio_source

    reference = split_chunk_audio_source(source)
    if reference is None:
        raise ValueError(f"Expected a chunk byte reference: {source!r}")
    path, offset, size = reference
    path = resolve_audio_source(path)
    with bf.BlobFile(path, "rb", streaming=True, buffer_size=min(size, 8 * 1024 * 1024)) as stream:
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"Truncated chunk payload {source!r}: expected {size} bytes, got {len(data)}")
    return data


class _BoundedAudioFile(io.RawIOBase):
    """Expose one embedded audio record as an independent seekable file."""

    def __init__(self, stream, offset, size):
        self.stream = stream
        self.offset = offset
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, min(self.size, base + offset))
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        self.stream.seek(self.offset + self.position)
        data = self.stream.read(count)
        if len(data) != count:
            raise EOFError("Truncated embedded audio record")
        buffer[:count] = data
        self.position += count
        return count


@contextmanager
def open_chunk_audio(source: str):
    """Seek within an embedded audio record without reading the whole record."""
    import blobfile as bf

    from verl.audio_cache import resolve_audio_source

    reference = split_chunk_audio_source(source)
    if reference is None:
        raise ValueError(f"Expected a chunk byte reference: {source!r}")
    path, offset, size = reference
    with bf.BlobFile(resolve_audio_source(path), "rb", streaming=True, buffer_size=min(size, 512 * 1024)) as stream:
        with _BoundedAudioFile(stream, offset, size) as record:
            yield record


_WAV_HEADER_PROBE_BYTES = 4096
# Sample-wise WAV encodings (PCM, IEEE float, A-law, mu-law): any frame range decodes on its own.
_RANGE_READABLE_WAV_FORMATS = (1, 3, 6, 7)


@dataclass(frozen=True)
class ChunkWavLayout:
    """Where the sample data of an uncompressed WAV payload sits inside a chunk file."""

    path: str
    data_offset: int
    frames: int
    sample_rate: int
    block_align: int
    fmt_chunk: bytes


def parse_chunk_wav_layout(head: bytes, path: str, offset: int, size: int) -> ChunkWavLayout | None:
    """Parse the leading bytes of a payload; None unless it is a range-readable WAV."""
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    fmt_chunk = None
    pos = 12
    while pos + 8 <= len(head):
        chunk_id = head[pos : pos + 4]
        chunk_len = int.from_bytes(head[pos + 4 : pos + 8], "little")
        if chunk_id == b"fmt ":
            if chunk_len < 16 or pos + 8 + chunk_len > len(head):
                return None
            fmt_chunk = head[pos : pos + 8 + chunk_len]
        elif chunk_id == b"data":
            if fmt_chunk is None:
                return None
            fmt_tag, _, sample_rate, _, block_align, _ = struct.unpack("<HHIIHH", fmt_chunk[8:24])
            if fmt_tag not in _RANGE_READABLE_WAV_FORMATS or block_align <= 0 or sample_rate <= 0:
                return None
            # Streaming writers may leave the data length unset; the payload size bounds it.
            data_len = min(chunk_len, size - (pos + 8))
            return ChunkWavLayout(path, offset + pos + 8, data_len // block_align, sample_rate, block_align, fmt_chunk)
        pos += 8 + chunk_len + (chunk_len & 1)
    return None


@functools.lru_cache(maxsize=65536)
def chunk_wav_layout(source: str) -> ChunkWavLayout | None:
    """Read only the header of a chunk WAV payload, so segments of long recordings can be range-read."""
    import blobfile as bf

    from verl.audio_cache import resolve_audio_source

    reference = split_chunk_audio_source(source)
    if reference is None:
        return None
    path, offset, size = reference
    path = resolve_audio_source(path)
    probe = min(size, _WAV_HEADER_PROBE_BYTES)
    with bf.BlobFile(path, "rb", streaming=True, buffer_size=probe) as stream:
        stream.seek(offset)
        head = stream.read(probe)
    return parse_chunk_wav_layout(head, path, offset, size)


def read_chunk_wav_frames(layout: ChunkWavLayout, start_frame: int, stop_frame: int):
    """Decode frames [start_frame, stop_frame) with one bounded range read; returns (audio, sample_rate)."""
    import blobfile as bf
    import soundfile as sf

    if not 0 <= start_frame < stop_frame <= layout.frames:
        raise ValueError(f"Invalid frame range [{start_frame}, {stop_frame}) for {layout.frames} frames")
    nbytes = (stop_frame - start_frame) * layout.block_align
    with bf.BlobFile(layout.path, "rb", streaming=True, buffer_size=min(nbytes, 8 * 1024 * 1024)) as stream:
        stream.seek(layout.data_offset + start_frame * layout.block_align)
        data = stream.read(nbytes)
    if len(data) != nbytes:
        raise EOFError(f"Truncated WAV range in {layout.path!r}: expected {nbytes} bytes, got {len(data)}")
    pad = b"\0" if nbytes & 1 else b""
    # RIFF aligns every chunk, including odd-length WAVEFORMATEX extensions.
    fmt_chunk = layout.fmt_chunk + (b"\0" if len(layout.fmt_chunk) & 1 else b"")
    riff_len = 4 + len(fmt_chunk) + 8 + nbytes + len(pad)
    wav = b"RIFF" + riff_len.to_bytes(4, "little") + b"WAVE" + fmt_chunk
    wav += b"data" + nbytes.to_bytes(4, "little") + data + pad
    return sf.read(io.BytesIO(wav))
