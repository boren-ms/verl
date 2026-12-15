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
"""Reproduce the nonspeech FSD seed vs V4A false-output analysis.

Every reference in this test set is empty, so any non-empty output is a false
output. A = seed, B = V4A; gain = 1 - B/A.

Inputs (under --data-dir; see README.md for how to download them):
  seed_wer.tsv, v4a_wer.tsv                 uuid \\t hypothesis \\t (empty ref), no header
  seed_asr_diagnostics.json, v4a_...json    diagnostics written by the eval pipeline
  seed_gen.txt, v4a_gen.txt                 JSON list; audio_ids[0], audio_duration_seconds
  si_emptytx_ins.json                       {model: {uuid: [insertions, raw_hyp]}}, from extract_si.py

Note: the TSV hypotheses are MoE pipeline outputs; the non_speech_eval row
replays verl's scorer on them, which approximates but is not a verl decode.

The FSD50K label map defaults to uuid_labels.tsv next to this script.
Output is Markdown on stdout.
"""

import argparse
import collections
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MODELS = ("seed", "v4a")
NAMES = {"seed": "seed", "v4a": "V4A"}

DUR_BINS = [
    (0, 2, "<2s"),
    (2, 5, "2–5s"),
    (5, 10, "5–10s"),
    (10, 20, "10–20s"),
    (20, 31, "20–31s"),
    (31, float("inf"), "≥31s"),
]
MIN_CLASS = 150
ENV_LABELS = {
    "Thunder",
    "Thunderstorm",
    "Rain",
    "Stream",
    "Bird_vocalization_and_bird_call_and_bird_song",
    "Insect",
    "Cricket",
    "Wind",
    "Ocean",
    "Water",
    "Raindrop",
}
VOICE_LABELS = {"Human_voice", "Singing", "Speech"}
LABELED_MATCHES = {"high", "medium"}

CJK_FILLER = re.compile(r"(嗯|啊|うん|음|哈|唉|哦|嘿|嗯哼|네|응|あ|아|어|はい)+")
EN_FILLER = re.compile(r"(?i)((no|oh|yeah|okay|ok|ah|eh|yes|huh|hm|hmm|mhm|wow|ha|um|ooh|mm)\s*)+")
TYPE_ORDER = [
    ("punct", "只有标点/符号（不算误输出）"),
    ("arabic", "阿拉伯文"),
    ("latin_word", "拉丁文字单词（非语气词）"),
    ("cjk_filler", "中/日/韩语气词（嗯、啊、うん、음 等）"),
    ("han_other", "汉字其他"),
    ("latin_long", "拉丁文字长句（≥5 词）"),
    ("latin_phrase", "拉丁文字短语（2–4 词）"),
    ("en_filler", "英语语气词/应答词（Hm、Oh、No、Yeah）"),
    ("other_script", "日文假名、印地语、韩文、泰文等"),
]
SCRIPTS = ("ARABIC", "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "LATIN")


def strip_punct(text):
    """Remove Unicode punctuation/symbols and collapse whitespace."""
    kept = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(kept.split())


def script_of(ch):
    name = unicodedata.name(ch, "")
    for s in SCRIPTS:
        if s in name:
            return s
    return "OTHER"


def classify(raw):
    text = strip_punct(raw)
    if not text:
        return "punct"
    scripts = {script_of(c) for c in text if not c.isspace() and not c.isdigit()}
    if "ARABIC" in scripts:
        return "arabic"
    if CJK_FILLER.fullmatch(text):
        return "cjk_filler"
    if scripts & {"HIRAGANA", "KATAKANA", "HANGUL"}:
        return "other_script"
    if "CJK" in scripts:
        return "han_other"
    if scripts <= {"LATIN"}:
        if EN_FILLER.fullmatch(text):
            return "en_filler"
        n = len(text.split())
        return "latin_long" if n >= 5 else "latin_phrase" if n >= 2 else "latin_word"
    return "other_script"


def pct(n, d):
    return f"{100.0 * n / d:.2f}%" if d else "—"


def gain(a, b):
    return f"{100.0 * (1 - b / a):.1f}%" if a else "—"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def load_tsv(path):
    csv.field_size_limit(sys.maxsize)
    with open(path, encoding="utf-8", newline="") as f:
        return {r[0]: (r[1] if len(r) > 1 else "") for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def load_durations(path):
    with open(path, encoding="utf-8") as f:
        return {
            item["audio_ids"][0]: float(item["audio_duration_seconds"]) for item in json.load(f) if "audio_ids" in item
        }


def load_labels(path):
    labels = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["match"] in LABELED_MATCHES and r["labels"]:
                labels[r["uuid"]] = set(r["labels"].split(","))
    return labels


def non_speech_errors(hyp):
    """Count errors with the repo scorer used by eval_nonspeech_fsd.yaml (None if not importable)."""
    sys.path.insert(0, str(REPO / "plugins" / "phimm" / "src"))
    try:
        from recipe.phimm.reward.asr_eval import non_speech_eval
    except ImportError as e:
        print(f"<!-- non_speech_eval unavailable: {e} -->\n")
        return None
    return {m: sum(non_speech_eval(h, "")["n_err"] for h in hyp[m].values()) for m in MODELS}


def rate_row(name, uuids, err):
    a = sum(err["seed"][u] for u in uuids)
    b = sum(err["v4a"][u] for u in uuids)
    n = len(uuids)
    return [name, f"{n:,}", f"{pct(a, n)}（{a:,}）", f"{pct(b, n)}（{b:,}）", gain(a, b)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO / "tmp" / "nonspeech_fsd")
    ap.add_argument("--labels", type=Path, default=HERE / "uuid_labels.tsv")
    ap.add_argument("--top", type=int, default=15, help="most common outputs to list per model")
    args = ap.parse_args()
    d = args.data_dir

    hyp = {m: load_tsv(d / f"{m}_wer.tsv") for m in MODELS}
    uuids = sorted(hyp["seed"])
    assert set(uuids) == set(hyp["v4a"]), "seed/V4A uuid sets differ"
    n = len(uuids)
    norm = {m: {u: strip_punct(hyp[m][u]) for u in uuids} for m in MODELS}
    fo = {m: {u: bool(norm[m][u]) for u in uuids} for m in MODELS}  # false output after punct strip
    with open(d / "si_emptytx_ins.json", encoding="utf-8") as f:
        si_raw = json.load(f)
    si = {m: {u: si_raw[m][u][0] > 0 for u in uuids} for m in MODELS}
    diag = {}
    for m in MODELS:
        with open(d / f"{m}_asr_diagnostics.json", encoding="utf-8") as f:
            diag[m] = json.load(f)
    dur = load_durations(d / "seed_gen.txt")

    print("# 非语音测试集 FSD：seed vs V4A 误输出（analyze.py 输出）\n")
    print(f"条数 {n:,}，总时长 {sum(dur[u] for u in uuids) / 3600:.1f} 小时。收益 = 1 - B/A（A = seed，B = V4A）。\n")

    print("## 1. 整体指标\n")
    rows = []

    def add(name, a, b, fmt):
        rows.append([name, fmt(a), fmt(b), gain(a, b)])

    cnt = {m: sum(fo[m].values()) for m in MODELS}
    sic = {m: sum(si[m].values()) for m in MODELS}
    rows.append(
        [
            "SI SER（EmptyTxWERInfo.Insertions>0）",
            f"{pct(sic['seed'], n)}（{sic['seed']:,}）",
            f"{pct(sic['v4a'], n)}（{sic['v4a']:,}）",
            gain(sic["seed"], sic["v4a"]),
        ]
    )
    rows.append(
        [
            "去标点后非空（本脚本）",
            f"{pct(cnt['seed'], n)}（{cnt['seed']:,}）",
            f"{pct(cnt['v4a'], n)}（{cnt['v4a']:,}）",
            gain(cnt["seed"], cnt["v4a"]),
        ]
    )
    nse = non_speech_errors(hyp)
    if nse:
        rows.append(
            [
                "非空（verl asr_eval.non_speech_eval，eval yaml 用的口径）",
                f"{pct(nse['seed'], n)}（{nse['seed']:,}）",
                f"{pct(nse['v4a'], n)}（{nse['v4a']:,}）",
                gain(nse["seed"], nse["v4a"]),
            ]
        )
    key = "empty_reference_with_hypothesis_count"
    rows.append(
        [
            "有输出（diagnostics）",
            f"{pct(diag['seed'][key], n)}（{diag['seed'][key]:,}）",
            f"{pct(diag['v4a'][key], n)}（{diag['v4a'][key]:,}）",
            gain(diag["seed"][key], diag["v4a"][key]),
        ]
    )
    add(
        "插入 token 总数（diagnostics）",
        diag["seed"]["inserted_token_count"],
        diag["v4a"]["inserted_token_count"],
        "{:,}".format,
    )
    for k in (3, 5):
        c = f"utterances_with_insertion_run_at_least_{k}_count"
        a, b = diag["seed"][c], diag["v4a"][c]
        rows.append(
            [f"含 ≥{k} 词连续插入（diagnostics）", f"{pct(a, n)}（{a:,}）", f"{pct(b, n)}（{b:,}）", gain(a, b)]
        )
    rows.append(
        [
            "最长插入串 token（diagnostics）",
            diag["seed"]["max_insertion_run_tokens"],
            diag["v4a"]["max_insertion_run_tokens"],
            "—",
        ]
    )
    print(table(["口径", "seed", "V4A", "收益"], rows), "\n")

    print("## 2. 输出类型（原始输出非空的条目）\n")
    types = {m: collections.Counter(classify(hyp[m][u]) for u in uuids if hyp[m][u].strip()) for m in MODELS}
    print(table(["类型", "seed", "V4A"], [[label, types["seed"][k], types["v4a"][k]] for k, label in TYPE_ORDER]), "\n")
    for m in MODELS:
        top = collections.Counter(norm[m][u] for u in uuids if fo[m][u]).most_common(args.top)
        print(f"{NAMES[m]} 最常见输出（去标点后）：" + "、".join(f"`{t[:60]}` {c}" for t, c in top) + "\n")

    print("## 3. 逐条对比（去标点后非空）\n")
    both = sum(fo["seed"][u] and fo["v4a"][u] for u in uuids)
    only_a = sum(fo["seed"][u] and not fo["v4a"][u] for u in uuids)
    only_b = [u for u in uuids if fo["v4a"][u] and not fo["seed"][u]]
    print(table(["", "条数"], [["两边都有", both], ["只有 seed 有", only_a], ["只有 V4A 有", len(only_b)]]), "\n")
    print("只有 V4A 有的输出：" + "、".join(f"`{hyp['v4a'][u]}`" for u in only_b) + "\n")
    both_types = collections.Counter(classify(hyp["v4a"][u]) for u in uuids if fo["seed"][u] and fo["v4a"][u])
    print("两边都有的条目里 V4A 输出类型：" + "、".join(f"{k} {c}" for k, c in both_types.most_common()) + "\n")

    print("## 4. 按音频时长（去标点后非空）\n")
    rows = []
    for lo, hi, name in DUR_BINS:
        sel = [u for u in uuids if lo <= dur[u] < hi]
        rows.append(rate_row(name, sel, fo))
    print(table(["时长", "条数", "seed", "V4A", "收益"], rows), "\n")

    print("## 5. 按 FSD50K 类别（SI SER）\n")
    labels = load_labels(args.labels)
    labeled = [u for u in uuids if u in labels]
    print(f"匹配到标签（high + medium）：{len(labeled):,} 条，占 {pct(len(labeled), n)}。\n")
    by_class = collections.defaultdict(list)
    for u in labeled:
        for lab in labels[u]:
            by_class[lab].append(u)
    rows = [rate_row("已标注部分整体", labeled, si)]
    big = [c for c, us in by_class.items() if len(us) >= MIN_CLASS]
    big.sort(key=lambda c: -sum(si["v4a"][u] for u in by_class[c]) / len(by_class[c]))
    rows += [rate_row(c, by_class[c], si) for c in big]
    print(f"≥{MIN_CLASS} 条的类别，按 V4A 误输出率降序（一条可属多个类别）：\n")
    print(table(["类别", "条数", "seed", "V4A", "收益"], rows), "\n")

    print("## 6. 环境声子集（SI SER）\n")
    env = [u for u in labeled if labels[u] & ENV_LABELS and not labels[u] & VOICE_LABELS]
    print("标签含 " + "、".join(sorted(ENV_LABELS)) + " 之一，且不含 " + "/".join(sorted(VOICE_LABELS)) + "：\n")
    print(table(["子集", "条数", "seed", "V4A", "收益"], [rate_row("环境声", env, si)]))


if __name__ == "__main__":
    main()
