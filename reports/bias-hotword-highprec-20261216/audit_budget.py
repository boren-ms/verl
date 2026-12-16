"""区分原表超预算、1000条上限裁剪与真实4096-token裁剪。"""

import gzip
import json
from collections import Counter, defaultdict

from analyze import ROOT


def main():
    for prefix in ("plus", "word"):
        summary_path = ROOT / f"{prefix}-summary.json"
        summary = json.loads(summary_path.read_text())
        with gzip.open(ROOT / f"{prefix}-segments.json.gz", "rt") as stream:
            segments = json.load(stream)
        totals = defaultdict(Counter)
        for segment in segments:
            capped = max(0, segment["terms"] - 1000)
            token_drops = segment["dropped"] - capped
            assert token_drops >= 0
            item = totals[segment["label"], segment["rule"]]
            item["segments"] += 1
            item["token_cut_segments"] += token_drops > 0
            item["token_cut_terms"] += token_drops
            item["cap_cut_terms"] += capped
        for row in summary["rows"]:
            item = totals[row["label"], row["rule"]]
            assert item.pop("segments") == 3889
            row.update(item)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
