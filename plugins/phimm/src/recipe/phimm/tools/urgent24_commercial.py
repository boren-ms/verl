"""Fail-closed commercial-material audit and preregistered URGENT holdout."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse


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
    from recipe.phimm.tools.urgent24_simulate import augmentation_parameters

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


def select_candidates(audit, seed=20261216):
    categories = {
        "crowd": (110, {"Chatter", "Crowd"}),
        "transport": (90, {"Bus", "Train", "Subway_and_metro_and_underground", "Rail_transport"}),
        "urban": (70, {"Traffic_noise_and_roadway_noise", "Walk_and_footsteps"}),
        "indoor": (60, {"Mechanical_fan", "Dishes_and_pots_and_pans", "Water_tap_and_faucet"}),
        "nature": (70, {"Rain", "Wind", "Stream"}),
    }
    randomizer = random.Random(seed)
    selected = []
    used = set()
    for category, (maximum, desired_labels) in categories.items():
        candidates = [
            record
            for record in audit["clips"]
            if record["tier"] == "A"
            and record["uploader"]
            and record["id"] not in used
            and desired_labels.intersection(record["labels"])
            and "Music" not in record["labels"]
        ]
        candidates.sort(key=lambda record: record["id"])
        randomizer.shuffle(candidates)
        for record in candidates[:maximum]:
            selected.append({**record, "category": category})
            used.add(record["id"])
    return {"seed": seed, "selection": "仅标签与许可；未读取音频、transcript 或 WER", "clips": selected}


class FreesoundPage(HTMLParser):
    def __init__(self, identifier):
        super().__init__(convert_charrefs=True)
        self.identifier = str(identifier)
        self.licenses = set()
        self.metadata = {}
        self.players = []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "a" and attributes.get("title") == "Go to the full license text":
            self.licenses.add(attributes.get("href", ""))
        if tag == "meta" and attributes.get("property", "").startswith("og:"):
            self.metadata[attributes["property"]] = attributes.get("content", "")
        if attributes.get("data-sound-id") == self.identifier:
            self.players.append(attributes)


def parse_freesound_page(html, identifier, uploader):
    parser = FreesoundPage(identifier)
    parser.feed(html)
    if len(parser.licenses) != 1 or len(parser.players) != 1:
        raise ValueError("原页没有唯一的 clip 播放器与许可声明")
    license_url = next(iter(parser.licenses))
    if license_tier(license_url) != "A":
        raise ValueError("原页当前许可不在 A 档")
    if parser.metadata.get("og:audio:artist") != uploader:
        raise ValueError("原页作者与发现元数据不符")
    canonical = parser.metadata.get("og:url", "")
    parsed = urlparse(canonical)
    if parsed.scheme != "https" or parsed.hostname != "freesound.org":
        raise ValueError("原页 canonical 来源异常")
    if parsed.path != f"/people/{uploader}/sounds/{identifier}/":
        raise ValueError("原页 clip 身份不符")
    player = parser.players[0]
    preview = player.get("data-ogg", "")
    parsed = urlparse(preview)
    expected_prefix = f"/previews/{int(identifier) // 1000}/{identifier}_"
    if (
        parsed.scheme != "https"
        or parsed.hostname != "cdn.freesound.org"
        or not parsed.path.startswith(expected_prefix)
        or not parsed.path.endswith(".ogg")
    ):
        raise ValueError("原页公开 preview 的域名或 clip 身份异常")
    duration = float(player["data-duration"])
    if not 5 <= duration <= 60:
        raise ValueError("候选原录音时长不在预注册 5–60 秒范围")
    return {
        "source": canonical,
        "license": license_url,
        "uploader": uploader,
        "title": player["data-title"],
        "duration": duration,
        "preview_url": preview,
        "audio_kind": "Freesound 公开 OGG preview，不冒称原始无损录音",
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
    candidates = commands.add_parser("candidates")
    candidates.add_argument("--audit", type=Path, required=True)
    candidates.add_argument("--output", type=Path, required=True)
    musan = commands.add_parser("audit-musan")
    musan.add_argument("--trees", type=Path, nargs="+", required=True)
    musan.add_argument("--free-sound-license", type=Path, required=True)
    musan.add_argument("--sound-bible-license", type=Path, required=True)
    musan.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit-fsd":
        result = audit_fsd(args.metadata, args.labels)
    elif args.command == "split":
        from recipe.phimm.tools.urgent24_simulate import read_meta

        result = stratified_holdout(read_meta(args.meta), args.seed)
    elif args.command == "audit-musan":
        from recipe.phimm.tools.urgent24_commercial_signal import audit_musan_noise

        members = [row["path"] for path in args.trees for row in json.loads(path.read_text())]
        clips = audit_musan_noise(members, args.free_sound_license.read_text(), args.sound_bible_license.read_text())
        result = {
            "observed_wav_count": len(clips),
            "official_readme_count": 932,
            "complete": len(clips) == 932,
            "tier_counts": dict(Counter(row["tier"] for row in clips)),
            "clips": clips,
            "approval_note": "逐文件盘点，不等于原始 tar 身份核验完成；不完整清单也不能冒称完整 MUSAN。",
        }
    else:
        result = select_candidates(json.loads(args.audit.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    omitted = {"clips", "partitions", "a_tier_label_counts"}
    print(json.dumps({key: value for key, value in result.items() if key not in omitted}, ensure_ascii=False))


if __name__ == "__main__":
    main()
