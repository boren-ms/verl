"""Window-level parity of vLLM vs HF greedy MOSS outputs on identical 90 s windows (M1 runs).

usage: python parity.py HF_RUN_DIR VLLM_RUN_DIR DATASET[,DATASET...] [--json OUT]
Per dataset: windows compared, identical raw text, identical prompt length, word/char
edit rate between the two outputs (event tags removed; zh by character), speaker-sequence
agreement and mean |start| difference of segments matched in order.
"""

import argparse
import glob
import json
from pathlib import Path

from vibevoice_asr.moss.format import parse_moss


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def units(segs, zh):
    text = " ".join(s.text for s in segs)
    return [c for c in text if not c.isspace()] if zh else text.lower().split()


def load(run_dir, ds):
    rows = {}
    for p in glob.glob(f"{run_dir}/{ds}/w*/details.raw.jsonl"):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


p = argparse.ArgumentParser()
p.add_argument("hf")
p.add_argument("vllm")
p.add_argument("datasets")
p.add_argument("--json", type=Path)
a = p.parse_args()
report = {}
for ds in a.datasets.split(","):
    zh = ds.startswith(("aishell", "alimeeting"))
    hf, vl = load(a.hf, ds), load(a.vllm, ds)
    assert set(hf) == set(vl), (ds, len(hf), len(vl))
    n = same = plen = 0
    err = ref = 0
    spk_agree = spk_total = 0
    dstart, nstart = 0.0, 0
    tok_h = tok_v = 0
    for sid in sorted(hf):
        for wh, wv in zip(hf[sid]["windows"], vl[sid]["windows"], strict=False):
            assert wh["offset"] == wv["offset"]
            n += 1
            same += wh["raw"] == wv["raw"]
            plen += wh["prompt_len"] == wv["prompt_len"]
            tok_h += wh["generated_tokens"]
            tok_v += wv["generated_tokens"]
            sh, sv = parse_moss(wh["raw"]), parse_moss(wv["raw"])
            uh, uv = units(sh, zh), units(sv, zh)
            err += edits(uh, uv)
            ref += len(uh)
            for x, y in zip(sh, sv, strict=False):
                spk_total += 1
                spk_agree += x.speaker == y.speaker
                dstart += abs(x.start - y.start)
                nstart += 1
    report[ds] = {
        "windows": n,
        "identical_raw_pct": 100 * same / n,
        "identical_prompt_len_pct": 100 * plen / n,
        "text_edit_rate_pct": 100 * err / max(ref, 1),
        "unit": "char" if zh else "word",
        "speaker_seq_agree_pct": 100 * spk_agree / max(spk_total, 1),
        "mean_abs_start_diff_s": dstart / max(nstart, 1),
        "generated_tokens_hf": tok_h,
        "generated_tokens_vllm": tok_v,
    }
    print(ds, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in report[ds].items()}), flush=True)
if a.json:
    a.json.write_text(json.dumps(report, indent=2))
