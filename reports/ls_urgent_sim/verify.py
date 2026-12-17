"""在远程校验八份音频覆盖、213条许可池及真实渲染的可复现性。"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import blobfile as bf
import soundfile as sf

from recipe.phimm.tools.urgent24_simulate import write_json

ROOT = Path("/tmp/ls_urgent_sim/step1")
MATERIAL = Path("/tmp/urgent24_commercial")
PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1"


def main():
    manifests = {}
    for split, expected in (("test-clean", 2620), ("test-other", 2939), ("dev-clean", 2703), ("dev-other", 2864)):
        for seed in (0, 1):
            directory = ROOT / "renders" / (split + "_seed" + str(seed))
            rows = [json.loads(line) for line in (directory / "data.jsonl").read_text().splitlines()]
            assert len(rows) == expected == len({row["id"] for row in rows})
            for row in rows:
                info = sf.info(row["audio_path"])
                assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
                assert info.frames == round(row["duration"] * 16000)
            manifests[directory.name] = {"count": len(rows), "all_mono_16k_pcm16": True}
    probe = ROOT / "renders/test-clean_seed0_probe/noisy"
    formal = ROOT / "renders/test-clean_seed0/noisy"
    repeated = []
    for path in sorted(probe.iterdir()):
        with path.open("rb") as first, (formal / path.name).open("rb") as second:
            assert hashlib.file_digest(first, "sha256").hexdigest() == hashlib.file_digest(second, "sha256").hexdigest()
        repeated.append(path.name)
    assert len(repeated) == 50
    selection = json.loads((MATERIAL / "plans/cal_minus/noise_selection.json").read_text())
    candidates = {
        row["id"]: row for row in json.loads((MATERIAL / "noise_official/candidate_statistics.json").read_text())
    }
    chosen = sorted({row["candidate_id"] for row in selection})
    assert len(chosen) == 213
    licenses = Counter()
    noise_digests = {}
    for identifier in chosen:
        row = candidates[identifier]
        licenses[str(row.get("license", row.get("license_url")))] += 1
        with Path(row["local_path"]).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        noise_digests[identifier] = digest
        if row.get("sha256"):
            assert digest == row["sha256"], identifier
    result = {
        "manifests": manifests,
        "probe_formal_identical_sha256_count": len(repeated),
        "selected_noise_count": len(chosen),
        "selected_noise_licenses": dict(licenses),
        "selected_noise_file_sha256": noise_digests,
    }
    write_json(ROOT / "verification.json", result)
    bf.copy(str(ROOT / "verification.json"), PREFIX + "/verification.json", overwrite=True)
    print(json.dumps({key: value for key, value in result.items() if key != "selected_noise_file_sha256"}), flush=True)


if __name__ == "__main__":
    main()
