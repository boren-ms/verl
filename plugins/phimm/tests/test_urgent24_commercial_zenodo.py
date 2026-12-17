"""Official split-ZIP identity checks, independent of network and audio models."""

import io
import struct
import zipfile

import pytest

from recipe.phimm.tools.urgent24_commercial_zenodo import decode_member, member_payload, parse_directory


def archive_member():
    payload = b"RIFF" + b"official-audio-placeholder" * 200
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("FSD50K.dev_audio/123.wav", payload)
    packed = stream.getvalue()
    central = packed.index(b"PK\x01\x02")
    end = packed.index(b"PK\x05\x06")
    member = parse_directory(packed[central:end])[0]
    return payload, packed, member


def test_official_member_roundtrip():
    payload, packed, member = archive_member()
    assert member["name"] == "FSD50K.dev_audio/123.wav"
    assert member["disk"] == 0
    assert decode_member(member_payload(packed, member), member) == payload


@pytest.mark.parametrize("field", ["size", "crc32"])
def test_member_identity_is_fail_closed(field):
    payload, packed, member = archive_member()
    compressed = member_payload(packed, member)
    member[field] += 1
    with pytest.raises(ValueError, match="CRC32 or length"):
        decode_member(compressed, member)


def test_member_local_header_identity():
    payload, packed, member = archive_member()
    with pytest.raises(ValueError, match="names differ"):
        member_payload(packed, {**member, "name": "other.wav"})
    with pytest.raises(ValueError, match="Truncated"):
        member_payload(packed[: 30 + len(member["name"])], member)


def test_split_directory_retains_disk_and_relative_offset():
    payload, packed, member = archive_member()
    central = bytearray(packed[packed.index(b"PK\x01\x02") : packed.index(b"PK\x05\x06")])
    struct.pack_into("<H", central, 34, 3)
    struct.pack_into("<I", central, 42, 900)
    parsed = parse_directory(central)[0]
    assert parsed["disk"] == 3
    assert parsed["offset"] == 900
