"""比较缓存/双CPU优化前后所有确定性统计，不比较运行时间。"""

import json
import sys
from pathlib import Path

before = json.loads(Path(sys.argv[1]).read_text())
after = json.loads(Path(sys.argv[2]).read_text())
for field in ("datasets", "segments"):
    assert before[field] == after[field], field
print(
    json.dumps(
        {
            "passed": True,
            "datasets": len(after["datasets"]),
            "settings": sum(len(settings) for settings in after["datasets"].values()),
            "statistics": sum(len(values) for settings in after["datasets"].values() for values in settings.values()),
            "before_seconds": before["elapsed_seconds"],
            "after_seconds": after["elapsed_seconds"],
        },
        ensure_ascii=False,
        indent=2,
    )
)
