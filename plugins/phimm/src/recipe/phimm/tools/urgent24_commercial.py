"""Fail-closed commercial-material audit and preregistered URGENT holdout."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, read_meta


def license_tier(license_url):
    parsed = urlparse(license_url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "creativecommons.org",
        "www.creativecommons.org",
    }:
        return "unverified"
    path = parsed.path.rstrip("/")
    if path == "/publicdomain/zero/1.0":
        return "A"
    parts = path.split("/")
    if len(parts) != 4 or parts[1] != "licenses" or parts[3] not in {"1.0", "2.0", "2.5", "3.0", "4.0"}:
        return "unverified"
    if parts[2] == "by":
        return "A"
    if parts[2] == "by-sa":
        return "B"
    if "nc" in parts[2].split("-"):
        return "excluded"
    return "unverified"


def audit_fsd(metadata_paths, label_paths):
    clips = {}
    for path in metadata_paths:
        for identifier, record in json.loads(Path(path).read_text()).items():
            if identifier in clips:
                raise ValueError(f"Duplicate FSD50K clip: {identifier}")
            clips[identifier] = {"id": identifier, **record}
    labels = {}
    for path in label_paths:
        with Path(path).open(newline="") as stream:
            for record in csv.DictReader(stream):
                identifier = record["fname"]
                if identifier in labels:
                    raise ValueError(f"Duplicate FSD50K label: {identifier}")
                labels[identifier] = record["labels"].split(",")
    if set(clips) != set(labels):
        raise ValueError("Clip metadata and ground-truth labels do not have identical coverage")
    counts = Counter()
    licenses = Counter()
    label_counts = Counter()
    records = []
    for identifier, record in sorted(clips.items()):
        license_url = record.get("license", "")
        tier = license_tier(license_url)
        counts[tier] += 1
        licenses[license_url] += 1
        if tier == "A":
            label_counts.update(labels[identifier])
        records.append(
            {
                "id": identifier,
                "license": license_url,
                "tier": tier,
                "title": record.get("title", ""),
                "uploader": record.get("uploader", ""),
                "source": f"https://freesound.org/s/{identifier}/",
                "labels": labels[identifier],
                "eligible_license_only": tier == "A",
                "approved_for_use": False,
            }
        )
    return {
        "total": len(records),
        "tier_counts": dict(counts),
        "license_counts": dict(licenses),
        "a_tier_label_counts": dict(label_counts.most_common()),
        "approval_note": "逐条许可分类不是素材准入；还需原始来源证据、音频身份和归属告知复核。",
        "clips": records,
    }


def stratified_holdout(rows, seed=20261216):
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate utterance IDs")
    strata = defaultdict(list)
    for row in rows:
        sample_rate = int(row["fs"])
        kind = augmentation_parameters(row["augmentation"], sample_rate)["kind"]
        strata[(kind, row["rir_uid"] != "none", sample_rate)].append(row["id"])
    randomizer = random.Random(seed)
    partitions = {"dev": [], "test": []}
    summary = []
    for (kind, has_rir, sample_rate), members in sorted(strata.items()):
        members = sorted(members)
        randomizer.shuffle(members)
        dev_count = len(members) // 2
        if len(members) % 2 and len(partitions["dev"]) <= len(partitions["test"]):
            dev_count += 1
        partitions["dev"].extend(members[:dev_count])
        partitions["test"].extend(members[dev_count:])
        summary.append(
            {
                "augmentation": kind,
                "has_rir": has_rir,
                "fs": sample_rate,
                "dev": dev_count,
                "test": len(members) - dev_count,
            }
        )
    for members in partitions.values():
        members.sort()
    identity = hashlib.sha256(json.dumps(partitions, sort_keys=True).encode()).hexdigest()
    return {
        "seed": seed,
        "method": "退化类型 × 有无 RIR × fs；层内稳定排序后随机对半，奇数层交替分配。",
        "sha256": identity,
        "partitions": partitions,
        "strata": summary,
        "forbidden_for_calibration": "test 的预测、WER、n_err 和 n_ref",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-fsd")
    audit.add_argument("--metadata", type=Path, nargs="+", required=True)
    audit.add_argument("--labels", type=Path, nargs="+", required=True)
    audit.add_argument("--output", type=Path, required=True)
    split = commands.add_parser("split")
    split.add_argument("--meta", type=Path, required=True)
    split.add_argument("--seed", type=int, default=20261216)
    split.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit-fsd":
        result = audit_fsd(args.metadata, args.labels)
    else:
        result = stratified_holdout(read_meta(args.meta), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    omitted = {"clips", "partitions", "a_tier_label_counts"}
    print(json.dumps({key: value for key, value in result.items() if key not in omitted}, ensure_ascii=False))


if __name__ == "__main__":
    main()
