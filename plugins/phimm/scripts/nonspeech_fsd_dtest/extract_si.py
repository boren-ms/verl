# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Extract per-utterance empty-reference insertions from SpeechInsights output.

Reads ``si_seed/UtteranceResults.json`` and ``si_v4a/UtteranceResults.json``
(about 240 MB each) and writes ``si_emptytx_ins.json``:
``{model: {uuid: [EmptyTxWERInfo.Insertions, OriginalRecognitionDisplay]}}``.
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def extract(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    out = {}
    for item in results:
        metric = item["Metrics"][0]
        insertions = int((metric.get("EmptyTxWERInfo") or {}).get("Insertions") or 0)
        ser = metric.get("SERValue")
        if ser is not None and bool(ser) != (insertions > 0):
            raise ValueError(f"SERValue disagrees with EmptyTxWERInfo for {item['UtteranceId']}")
        out[item["UtteranceId"]] = [insertions, item.get("OriginalRecognitionDisplay") or ""]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=REPO / "tmp" / "nonspeech_fsd")
    args = ap.parse_args()
    result = {m: extract(args.data_dir / f"si_{m}" / "UtteranceResults.json") for m in ("seed", "v4a")}
    with open(args.data_dir / "si_emptytx_ins.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print({m: (len(v), sum(x[0] > 0 for x in v.values())) for m, v in result.items()})


if __name__ == "__main__":
    main()
