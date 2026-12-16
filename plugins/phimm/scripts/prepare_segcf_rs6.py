"""Prepare immutable org rs6 manifests on remote idle CPU with nice19 and one thread.

Keep one view of every org row in its original order, then retain the sc4 mix
quotas/seeds in the training loader. FL always has six segments, including short
parents, as explicitly approved. No audio decoding/re-encoding or reference cuts.
"""

import argparse
import gzip
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np

from recipe.phimm.data.dataset import random_split

BLOB = "az://orngwus2cresco/data/boren/data/Training/"
DEST = BLOB + "random_rs6_evenjitter_segcf_org_20261216_v1/"
ENTRIES = [
    ("earnings", BLOB + "2611v2s3a_eur_full_verb_v1/earnings_org.jsonl", 22481, 43),
    ("fisher", BLOB + "earnings_fl_fisher_split_20261130_v1/fisher_org.jsonl", 25994, 47),
    ("quartr", BLOB + "2611v2s3a_eur_full_verb_v1/quartr_b2_1st74_org.jsonl", 9219, 53),
    (
        "ml1k",
        "az://orngwus2cresco/data/speech/users/boren/foreign_language_1k_09e24427354c1064/train_1k.jsonl",
        11000,
        51,
    ),
    ("fl", BLOB + "earnings_fl_fisher_split_20261130_v1/fl_org.jsonl", 1928, 45),
]


def sha256(path):
    """Hash the actual compressed artifact or source bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    """Read a local immutable JSONL manifest."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def download(uri, path):
    """Cache a source without printing storage credentials."""
    if not path.exists():
        with bf.BlobFile(uri, "rb") as source, path.open("wb") as target:
            while chunk := source.read(4 * 1024 * 1024):
                target.write(chunk)


class OneRow:
    """Call the production transform while preserving the original source index."""

    def __init__(self, row, index):
        self.row, self.index = row, index

    def map(self, function, **kwargs):
        """Expose the same mapping contract as a Dataset, without Arrow per row."""
        return {**self.row, **function(self.row, self.index)}


def summarize(values):
    """Report duration distributions in seconds."""
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "p5": float(np.quantile(values, 0.05)),
        "p50": float(np.median(values)),
        "below_2s_percent": float((values < 2).mean() * 100),
        "min": float(values.min()),
    }


def publish(path, uri):
    """Publish a new artifact, refusing to replace different existing bytes."""
    expected = sha256(path)
    if not bf.exists(uri):
        with path.open("rb") as source, bf.BlobFile(uri, "wb") as target:
            while chunk := source.read(4 * 1024 * 1024):
                target.write(chunk)
    digest = hashlib.sha256()
    with bf.BlobFile(uri, "rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            digest.update(chunk)
    assert digest.hexdigest() == expected, "Published bytes differ; never overwrite an existing dataset"
    return expected


def main():
    """Generate and verify five full manifests and selected-quota statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/segcf-rs6-data"))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    output = root / "published"
    output.mkdir(exist_ok=True)
    ml_path = root / "ml1k-sc4.jsonl.gz"
    download(BLOB + "random_sc4_segcf_repro_twice_min1s_20261215_v1/multilingual_1k_sc4_2x.jsonl.gz", ml_path)
    durations = {}
    for row in read_rows(ml_path):
        parent = row["audio_path"][0].rsplit("#", 1)[0].removesuffix("#0%:100%")
        durations[parent] = row["audio_length"]
    report = {
        "observed_PST": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "data_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha256(__file__),
        "split": {"count": [6, 6], "mode": "even_jitter", "jitter": 0.2, "seed": 42},
        "FL_short_segments_explicitly_approved": True,
        "sources": {},
    }
    for name, uri, quota, seed in ENTRIES:
        path = root / (name + "-org.jsonl")
        download(uri, path)
        rows = list(read_rows(path))
        selected_indices = np.random.default_rng(seed).permutation(len(rows))[:quota].tolist()
        selected = set(selected_indices)
        lengths, parent_lengths = [], []
        filename = name + "_rs6.jsonl.gz"
        target = output / filename
        temporary = output / (filename + ".tmp")
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for index, row in enumerate(rows):
                original = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
                if isinstance(original, list):
                    assert len(original) == 1, "org must reference exactly one complete parent"
                    original = original[0]
                assert isinstance(original, str)
                parent = original.removesuffix("#0%:100%")
                duration = row.get("audio_length") or durations.get(parent)
                assert duration and duration > 0, (name, row.get("id"), "missing duration")
                candidate = random_split(
                    OneRow({**row, "audio_path": parent}, index), count=[6, 6], mode="even_jitter", jitter=0.2, seed=42
                )
                candidate.update(
                    audio_length=duration,
                    original_id=row.get("id"),
                    original_audio_path=original,
                    random_segment_count=6,
                    random_segment_seed=42 + index,
                    random_segment_mode="even_jitter",
                    random_segment_jitter=0.2,
                )
                assert candidate["text"] == row["text"] and len(candidate["audio_path"]) == 6
                if index in selected:
                    parent_lengths.append(duration)
                    for part in candidate["audio_path"]:
                        a, b = map(float, part.rsplit("#", 1)[1].replace("%", "").split(":"))
                        lengths.append((b - a) * duration / 100)
                stream.write((json.dumps(candidate, ensure_ascii=False) + "\n").encode())
        temporary.replace(target)
        info = {
            "org_uri": uri,
            "org_sha256": sha256(path),
            "manifest_uri": DEST + filename,
            "manifest_sha256": sha256(target),
            "full_rows": len(rows),
            "selected_rows": quota,
            "sampling_seed": seed,
            "selected_indices_sha256": hashlib.sha256(json.dumps(selected_indices).encode()).hexdigest(),
            "selected_K_counts": {"6": quota},
            "selected_segment_seconds": summarize(lengths),
            "selected_parent_seconds": summarize(parent_lengths),
            "parent_and_reference_unchanged": True,
        }
        if args.publish:
            info["readback_verified"] = publish(target, DEST + filename) == info["manifest_sha256"]
        report["sources"][name] = info
        print(json.dumps({name: info}, ensure_ascii=False), flush=True)
    provenance = output / "provenance.json"
    provenance.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.publish:
        publish(provenance, DEST + "provenance.json")
    print(json.dumps({"provenance_uri": DEST + "provenance.json", "data_commit": report["data_commit"]}))


if __name__ == "__main__":
    main()
