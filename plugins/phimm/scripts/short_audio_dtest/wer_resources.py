# Copyright 2026 Bo Ren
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
"""Install the ten missing language WFSTs without changing the pinned SI binary."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

SOURCE = (
    "az://orngwus2cresco/data/speech/users/ruchaofan/packages/speechinsight_tools/linux-x64/framework-dependent/wfst"
)
LANGUAGES = ("ar-BH", "de", "es", "fr", "it", "ja", "ko", "pt", "tr", "zh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from recipe.phimm.reward import asr_inhouse_measure as measure

    pack = measure.ensure_pack_dir(None)
    target = measure._lib_path(pack) / "wfst"
    existing = json.loads(args.output.read_text()) if args.output.exists() else None
    if existing is not None:
        if all(
            (target / name).is_file() and hashlib.sha256((target / name).read_bytes()).hexdigest() == sha
            for name, sha in existing["sha256"].items()
        ):
            print("Existing WFST receipt and all hashes verified")
            return

    def download(language):
        subprocess.run(
            ["bbb", "sync", "--concurrency", "16", SOURCE + "/" + language + "/", str(target / language) + "/"],
            check=True,
            capture_output=True,
        )
        print("WFST ready: " + language, flush=True)

    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        list(executor.map(download, LANGUAGES))
    files = [p for language in LANGUAGES for p in (target / language).rglob("*") if p.is_file()]
    assert files and all(any(p.name.endswith("tokenize.bin") for p in (target / lang).rglob("*")) for lang in LANGUAGES)
    result = dict(
        source=SOURCE,
        target=str(target),
        languages=LANGUAGES,
        total_files=len(files),
        total_bytes=sum(p.stat().st_size for p in files),
        sha256={str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        binary_version=measure.SPEECHINSIGHT_VERSION,
        binary_sha256=hashlib.sha256(measure._metric_bin(pack).read_bytes()).hexdigest(),
        note="Additional WFST data from existing Orange speechinsight_tools; SI executable unchanged",
    )
    if existing is not None and result["sha256"] != existing["sha256"]:
        raise ValueError("Downloaded WFST data differs from the pinned receipt; refusing replacement")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}))


if __name__ == "__main__":
    main()
