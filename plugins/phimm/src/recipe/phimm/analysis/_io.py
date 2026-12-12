"""Shared readers and provenance helpers for ``recipe.phimm.analysis``."""

import hashlib
import json
import subprocess
from pathlib import Path


class MissingDependencyError(ImportError):
    """Raised with an install hint instead of silently degrading."""


def require(module, hint):
    """Import ``module`` or raise :class:`MissingDependencyError` naming ``hint``."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MissingDependencyError(f"{module} is required for this analysis; install it with: {hint}") from error


def open_text(path):
    """Open a local path or a Blob URI (``az://``) for text reading."""
    path = str(path)
    if path.startswith(("az://", "https://")):
        bf = require("blobfile", "uv pip install blobfile")
        return bf.BlobFile(path, "r")
    return open(path, encoding="utf-8")


def read_jsonl(path):
    with open_text(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit(path=None):
    """Commit of the checkout holding this package, or ``None`` outside git."""
    cwd = Path(path or __file__).resolve().parent
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def scorer_provenance():
    """Identify the English WER scorer: verl commit plus normalizer file hashes.

    Numbers produced before and after ``de22ea9a`` (spelling map sync) and
    ``ab6d6ee9`` (upstream open_asr_leaderboard normalizer) are not comparable;
    reports must quote this block.
    """
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "reward" / "asr_eval.py",
        root / "utils" / "open_asr_normalizer" / "upstream" / "normalizer.py",
        root / "utils" / "open_asr_normalizer" / "upstream" / "english_abbreviations.py",
    ]
    return {
        "scorer": "recipe.phimm.reward.asr_eval.measure_openasr_en_wer (kaldialign merge_compounds=True)",
        "verl_commit": git_commit(root),
        "sha256": {str(p.relative_to(root.parent.parent)): sha256_file(p) for p in files if p.exists()},
    }


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    import csv

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def detail_unit(row):
    """``(unit_id, corpus, detail)`` for a ``val_data_gen`` or ``result_details`` row.

    ``val_data_gen`` rows carry an ``asr_detail`` JSON string; the unit is the
    parent recording (``extra_info.parent_audio_path``, else the audio path
    without its ``#start:end`` selector). ``result_details`` rows use ``id``,
    ``audio_file`` or ``audio_path``.
    """
    detail = row.get("asr_detail")
    if detail is not None:
        detail = json.loads(detail) if isinstance(detail, str) else detail
        info = detail.get("extra_info") or {}
        unit = info.get("parent_audio_path") or detail.get("parent_audio_path") or detail["audio_path"].split("#")[0]
        corpus = row.get("asr_data_source") or detail.get("data_source")
        return unit, corpus, detail
    for key in ("id", "audio_file", "audio_path", "utt_id"):
        if row.get(key) is not None:
            return str(row[key]), row.get("data_source") or row.get("dataset"), row
    raise ValueError(f"cannot identify the unit of row with keys {sorted(row)}")
