"""Dump M3 prefix evidence for manual inspection: exemplar source text vs what the model wrote in the prefix.

usage: python manual_check.py M3_RUN_DIR DATASET SESSION_ID WINDOW[,WINDOW...] >> out.md
"""

import glob
import json
import sys

from vibevoice_asr.moss.format import parse_moss
from vibevoice_asr.moss.memory import replay

HEADER = (
    "| i | 全局 | 片段来源（会话时间） | 来源处 M3 文本 | 前缀位置 "
    "| 模型在前缀里的输出（局部编号: 文本） | 多数局部编号 | 沿用 |"
)

run, ds, sid, wins = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
row = next(
    json.loads(ln)
    for f in glob.glob(f"{run}/{ds}/w*/details.raw.jsonl")
    for ln in open(f)
    if json.loads(ln)["id"] == sid
)
segs = replay(row["windows"])
print(f"\n### {ds} / {sid}\n")
for wi in wins:
    w = row["windows"][wi]
    print(f"#### 窗口 {wi}（offset {w['offset']} s，前缀 {w['prefix_len']} s，{len(w['exemplars'])} 个片段）\n")
    print(HEADER)
    print("|---|---|---|---|---|---|---|---|")
    out = parse_moss(w["raw"])
    for i, e in enumerate(w["exemplars"]):
        src = " ".join(
            s.text for s in segs if s.speaker == e["speaker"] and s.end > e["src_start"] and s.start < e["src_end"]
        )
        inside = [s for s in out if s.end > e["pos_start"] and s.start < e["pos_end"]]
        pre = " / ".join(f"{s.speaker}: {s.text}" for s in inside)
        span = f"{e['src_start']:.2f}–{e['src_end']:.2f}"
        pos = f"{e['pos_start']:.2f}–{e['pos_end']:.2f}"
        ok = "是" if w["followed"][i] else "否"
        loc = w["exemplar_local"][i]
        print(f"| {i + 1} | {e['speaker']} | {span} | {src[:80]} | {pos} | {pre[:120]} | {loc} | {ok} |")
    print(f"\n映射 `{w['local_to_global']}`，计数 `{w['map_counts']}`\n")
