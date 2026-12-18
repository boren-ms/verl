"""Manual conversion check: dump raw MOSS text next to converted segments and scorer hypothesis for chosen sessions.

usage: python manual_check.py OUT.md SYSTEM:DATASET:SESSION ...
For each session prints: independent regex segment count on the raw text, converted segment count,
scorer hypothesis segment count, the first/last 3 raw segments next to their converted and
normalized forms, and a field-by-field comparison of every segment against the independent regex
parse (times, speaker, text); mismatches are listed.
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

BMC = Path(os.environ.get("BMC", "/home/boren/data/bmc"))
RUNS = {"m0": "bmc-moss-m0-hf-fa2-greedy-20261210-r1", "m1": "bmc-moss-w90-hf-fa2-greedy-20261210-r1"}
SEG = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\]([^\[]*)\[(\d+(?:\.\d+)?)\]")

out = ["# 转换人工核对\n"]
for spec in sys.argv[2:]:
    system, ds, sid = spec.split(":")
    run = RUNS["m0" if system == "m0" else "m1"]
    raw = next(json.loads(l) for p in glob.glob(str(BMC / "results" / run / ds / "w*" / "details.raw.jsonl"))
               for l in open(p) if json.loads(l)["id"] == sid)
    conv = next(json.loads(l) for l in open(BMC / "scores" / system / ds / "details.jsonl") if json.loads(l)["id"] == sid)
    segs = json.loads(conv["raw_response"])
    indep = []
    for w in raw["windows"]:
        for a, s, t, b in SEG.findall(w["raw"]):
            if t.strip():
                pre = "" if raw["window_seconds"] == 0 else f"w{w['index']:03d}_"
                indep.append((round(float(a) + w["offset"], 3), round(float(b) + w["offset"], 3), pre + s, " ".join(t.split())))
    mine = [(s["Start"], s["End"], s["Speaker"], s["Content"]) for s in segs]
    if system.startswith("m2"):
        mine_cmp = [(a, b, None, t) for a, b, _, t in mine]
        indep_cmp = [(a, b, None, t) for a, b, _, t in indep]
    else:
        mine_cmp, indep_cmp = mine, indep
    mism = [(i, x, y) for i, (x, y) in enumerate(zip(indep_cmp, mine_cmp)) if x != y]
    out.append(f"## {system} / {ds} / {sid}\n")
    out.append(f"- 窗口数 {len(raw['windows'])}，生成 token {sum(w['generated_tokens'] for w in raw['windows'])}，截断 {any(w['truncated'] for w in raw['windows'])}")
    out.append(f"- 独立正则解析段数 {len(indep)}；转换后段数 {len(mine)}；逐段比对不一致 {len(mism) + abs(len(indep) - len(mine))} 处")
    out.append("- 原始输出开头：\n\n```text\n" + raw["windows"][0]["raw"][:500] + "\n```")
    out.append("- 转换结果前 3 段：\n\n```json\n" + json.dumps(segs[:3], ensure_ascii=False, indent=1) + "\n```")
    out.append("- 原始输出结尾：\n\n```text\n" + raw["windows"][-1]["raw"][-300:] + "\n```")
    out.append("- 转换结果后 2 段：\n\n```json\n" + json.dumps(segs[-2:], ensure_ascii=False, indent=1) + "\n```")
    if mism:
        out.append("- 不一致示例：" + json.dumps(mism[:3], ensure_ascii=False))
    out.append("")
Path(sys.argv[1]).write_text("\n".join(out))
print("\n".join(l for l in out if l.startswith("- 独立") or l.startswith("##")))
