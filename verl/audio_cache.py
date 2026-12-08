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

import fcntl
import hashlib
import json
import logging
import multiprocessing
import os
import signal
import subprocess
import threading
import uuid
from pathlib import Path

from verl.audio_chunk import split_chunk_audio_source
from verl.audio_source import map_audio_spec, parse_audio_spec
from verl.audio_zip import split_zip_audio_source

logger = logging.getLogger(__name__)

ORANGE_DATA_PREFIX = "az://orngwus2cresco/data/"
LOCAL_DATA_ROOT = Path(os.getenv("VERL_AUDIO_CACHE_ROOT", "~/data")).expanduser()
LOCK_ROOT = Path("/tmp/verl-audio-locks")
BLOB_READ_TIMEOUT_SECONDS = int(os.getenv("VERL_BLOB_READ_TIMEOUT_SECONDS", "120"))
BLOB_READ_RETRY_LIMIT = int(os.getenv("VERL_BLOB_READ_RETRY_LIMIT", "10"))

_CACHE_SERVER_PROCESS = None
_CACHE_SERVER_QUEUE = None
_CACHE_SERVER_OWNER_PID = None
_CACHE_SERVER_LOCK = threading.Lock()


class RemoteAudioCacheError(RuntimeError):
    """Raised when an Orange audio object cannot be cached locally."""


def split_audio_sources(source: str | dict) -> list[str | dict]:
    """Split a concatenated audio reference while preserving single paths."""
    spec = parse_audio_spec(source)
    if spec is not None:
        # A semicolon inside JSON belongs to the enclosed audio reference.
        parts = split_audio_sources(spec["audio_path"])
        if len(parts) == 1:
            return [source]
        if isinstance(source, dict):
            return [{**spec, "audio_path": part} for part in parts]
        return [json.dumps({**spec, "audio_path": part}) for part in parts]
    parts = source.split(";")
    if len(parts) > 1:
        parts = [part.strip() for part in parts]
        if any(not part for part in parts):
            raise ValueError(f"Empty audio path in concatenated source: {source!r}")
    return parts


def _split_audio_source(source: str | dict) -> tuple[str, str]:
    """Separate the physical file from optional chunk and trailing time selectors."""
    spec = parse_audio_spec(source)
    if spec is not None:
        return _split_audio_source(spec["audio_path"])
    suffix = ""
    while "#" in source:
        file_path, separator, time_range = source.rpartition("#")
        if ":" in time_range:
            source = file_path
            suffix = f"{separator}{time_range}{suffix}"
        else:
            break

    byte_reference = split_chunk_audio_source(source) or split_zip_audio_source(source)
    if byte_reference is not None:
        archive, offset, size = byte_reference
        return archive, f"!{offset}:{size}{suffix}"

    parts = source.rsplit(":", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0], f":{parts[1]}:{parts[2]}{suffix}"
    return source, suffix


def local_audio_source(source: str | dict) -> str | dict:
    """Map an Orange audio reference to its persistent local equivalent."""
    mapped = map_audio_spec(source, local_audio_source)
    if mapped is not None:
        return mapped
    if ";" in source:
        return ";".join(local_audio_source(part) for part in split_audio_sources(source))
    file_path, suffix = _split_audio_source(source)
    if not file_path.startswith(ORANGE_DATA_PREFIX):
        return source
    relative_path = file_path.removeprefix(ORANGE_DATA_PREFIX)
    return f"{LOCAL_DATA_ROOT / relative_path}{suffix}"


def resolve_audio_source(source: str | dict) -> str | dict:
    """Prefer an existing local copy of an Orange audio reference."""
    mapped = map_audio_spec(source, resolve_audio_source)
    if mapped is not None:
        return mapped
    if ";" in source:
        return ";".join(resolve_audio_source(part) for part in split_audio_sources(source))
    local_source = local_audio_source(source)
    local_file, _ = _split_audio_source(local_source)
    return local_source if local_source != source and Path(local_file).is_file() else source


def _run_bbb_transfer(remote_path: str, local_path: Path) -> None:
    command = ["bbb", "cp", remote_path, str(local_path)]
    for attempt in range(1, BLOB_READ_RETRY_LIMIT + 1):
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=BLOB_READ_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = process.communicate()
                raise subprocess.TimeoutExpired(
                    command,
                    BLOB_READ_TIMEOUT_SECONDS,
                    output=stdout,
                    stderr=stderr,
                ) from exc
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            local_path.unlink(missing_ok=True)
            if attempt == BLOB_READ_RETRY_LIMIT:
                raise RemoteAudioCacheError(
                    f"Failed to cache remote audio after {BLOB_READ_RETRY_LIMIT} attempts: {remote_path}"
                ) from exc
            logger.warning(
                "Failed to cache remote audio %s (attempt %d/%d); retrying.",
                remote_path,
                attempt,
                BLOB_READ_RETRY_LIMIT,
            )


def _copy_remote_file(remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = local_path.with_name(f"{local_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    _run_bbb_transfer(remote_path, temp_path)
    os.replace(temp_path, local_path)


def _ensure_cached_remote_file(remote_path: str, local_path: Path) -> None:
    if local_path.is_file():
        return

    LOCK_ROOT.mkdir(parents=True, exist_ok=True)
    lock_name = hashlib.sha256(str(local_path).encode()).hexdigest()
    with (LOCK_ROOT / f"{lock_name}.lock").open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not local_path.is_file():
            _copy_remote_file(remote_path, local_path)


def cache_audio_source(source: str | dict) -> str | dict:
    """Cache the physical Orange file under ``~/data``, preserving chunk and time selectors."""
    mapped = map_audio_spec(source, cache_audio_source)
    if mapped is not None:
        return mapped
    if ";" in source:
        return ";".join(cache_audio_source(part) for part in split_audio_sources(source))
    local_source = local_audio_source(source)
    if local_source == source:
        return source
    remote_file, _ = _split_audio_source(source)
    local_file, _ = _split_audio_source(local_source)
    local_path = Path(local_file)
    _ensure_cached_remote_file(remote_file, local_path)
    return local_source


def _cache_sources(sources):
    """Deduplicate physical files across concatenated references and selectors."""
    files = {}
    for source in sources:
        if isinstance(source, list):
            files.update(dict.fromkeys(_cache_sources(source)))
            continue
        if not isinstance(source, str | dict) or not source:
            continue
        try:
            parts = split_audio_sources(source)
        except ValueError as exc:
            logger.warning("Invalid audio source %s: %s", source, exc)
            continue
        for part in parts:
            try:
                physical_file, _ = _split_audio_source(part)
            except ValueError as exc:
                logger.warning("Invalid audio source %s: %s", part, exc)
                continue
            files[physical_file] = None
    return tuple(files)


def _audio_cache_server(request_queue) -> None:
    """Cache submitted source batches in a dedicated process."""
    from concurrent.futures import ThreadPoolExecutor

    while True:
        request_type, payload, max_workers = request_queue.get()
        if request_type == "dataset":
            ds, fields = payload
            sources = (source for field in fields for source in ds[field])
        else:
            sources = payload
        sources = _cache_sources(sources)
        if not sources:
            continue
        with ThreadPoolExecutor(max_workers=min(max_workers, len(sources))) as executor:
            for source, error in zip(sources, executor.map(_cache_audio_source_safely, sources), strict=True):
                if error is not None:
                    logger.warning("Failed to cache audio %s: %s", source, error)


def _cache_audio_source_safely(source: str):
    try:
        cache_audio_source(source)
    except Exception as exc:
        return exc
    return None


def _submit_audio_cache_request(request) -> None:
    global _CACHE_SERVER_PROCESS, _CACHE_SERVER_QUEUE, _CACHE_SERVER_OWNER_PID
    owner_pid = os.getpid()
    with _CACHE_SERVER_LOCK:
        if (
            _CACHE_SERVER_PROCESS is None
            or _CACHE_SERVER_OWNER_PID != owner_pid
            or not _CACHE_SERVER_PROCESS.is_alive()
        ):
            _CACHE_SERVER_QUEUE = multiprocessing.Queue()
            _CACHE_SERVER_PROCESS = multiprocessing.Process(
                target=_audio_cache_server,
                args=(_CACHE_SERVER_QUEUE,),
                name="verl-audio-cache",
                daemon=True,
            )
            _CACHE_SERVER_PROCESS.start()
            _CACHE_SERVER_OWNER_PID = owner_pid
        _CACHE_SERVER_QUEUE.put_nowait(request)


def submit_audio_cache(sources, max_workers: int = 16) -> None:
    """Submit audio references for background caching without waiting for them."""
    sources = _cache_sources(sources)
    if sources:
        _submit_audio_cache_request(("sources", sources, max(1, int(max_workers))))


def submit_audio_cache_dataset(ds, fields, max_workers: int = 16) -> None:
    """Submit dataset audio fields without reading them in the caller process."""
    fields = tuple(field for field in fields if field in ds.column_names)
    if fields:
        _submit_audio_cache_request(("dataset", (ds, fields), max(1, int(max_workers))))


def localize_audio_source(source: str | dict) -> str | dict:
    """Prefer or cache a local copy of an Orange audio reference."""
    mapped = map_audio_spec(source, localize_audio_source)
    if mapped is not None:
        return mapped
    if ";" in source:
        return ";".join(localize_audio_source(part) for part in split_audio_sources(source))
    resolved_source = resolve_audio_source(source)
    if resolved_source != source:
        return resolved_source
    if source.startswith(ORANGE_DATA_PREFIX):
        return cache_audio_source(source)
    return source
