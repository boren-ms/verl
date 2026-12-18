"""Summarize LS clean-teacher OPD groups against seed@0 and control A (gains are 1 - B/A).

The verdict needs --pred for A and the group (utterance-level paired bootstrap).

Usage::

    python reports/ls_clean_teacher_opd/summarize.py --seed seed0.metrics.json --a a400.metrics.json \
        --group D1=d1_400.metrics.json --group S=s_400.metrics.json [--pred A=a400.jsonl --pred D1=d1_400.jsonl]
"""

import argparse
import json
from collections import defaultdict

import numpy as np

SOURCES = [
    "ls_test_clean_original",
    "ls_test_clean_seed0",
    "ls_test_clean_seed1",
    "ls_test_other_original",
    "ls_test_other_seed0",
    "ls_test_other_seed1",
    "urgent2024_clean",
    "urgent2024",
    "earnings21",
    "earnings22",
    "coraal",
]
EXTRA = {"coraal_macro": "val-core/coraal/macro_p_err/mean@1", "openlong_macro": "val-core/openlong/macro_p_err/mean@1"}
# (clean, noisy) pairs for WERR = 1 - noisy/clean.
PAIRS = {
    "LS test-clean (seed0)": ("ls_test_clean_original", "ls_test_clean_seed0"),
    "LS test-other (seed0)": ("ls_test_other_original", "ls_test_other_seed0"),
    "LS test-clean (seed1)": ("ls_test_clean_original", "ls_test_clean_seed1"),
    "LS test-other (seed1)": ("ls_test_other_original", "ls_test_other_seed1"),
    "URGENT": ("urgent2024_clean", "urgent2024"),
}


def load(path):
    metrics = json.load(open(path))["metrics"]
    out = {}
    for source in SOURCES:
        key = f"val-core/{source}/p_err/mean@1"
        if key in metrics:
            out[source] = 100 * metrics[key]
    for name, key in EXTRA.items():
        if key in metrics:
            out[name] = 100 * metrics[key]
    return out


def gain(a, b):
    return 1 - b / a


def fmt(a, b):
    return f"WER {a:.4f} → {b:.4f}（收益 {gain(a, b):+.2%}）"


def werr(wer, pair):
    clean, noisy = PAIRS[pair]
    if clean in wer and noisy in wer:
        return gain(wer[clean], wer[noisy])
    return None


def utterance_counts(path):
    counts = defaultdict(dict)
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            source = row["asr_data_source"]
            if source not in SOURCES[:8]:
                continue
            detail = json.loads(row["asr_detail"])
            identifier = (detail.get("extra_info") or {}).get("id") or detail.get("audio_path")
            assert identifier not in counts[source], f"duplicate utterance {identifier}"
            counts[source][identifier] = (float(row["n_err"]), float(row["n_ref"]))
    return counts


RUNAWAY_RULE = (
    "输出词数 > 3×参考词数且多出 ≥10 个词，或输出里有某个 n-gram（n=1–8）连续重复 ≥5 次而参考里没有这种连续重复"
)


def repeated_ngrams(words, max_n=8, times=5):
    found = set()
    for n in range(1, max_n + 1):
        for start in range(0, len(words) - n * times + 1):
            gram = words[start : start + n]
            if all(words[start + k * n : start + (k + 1) * n] == gram for k in range(1, times)):
                found.add(tuple(gram))
    return found


def is_runaway(hyp, ref, n_ref):
    words = hyp.split()
    if len(words) > 3 * n_ref and len(words) - n_ref >= 10:
        return True
    return bool(repeated_ngrams(words) - repeated_ngrams(ref.split()))


def runaway_counts(path):
    """Per data source: (runaway utterances, utterances, extra errors on runaway utterances)."""
    counts = defaultdict(lambda: [0, 0, 0.0])
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            entry = counts[row["asr_data_source"]]
            entry[1] += 1
            n_ref = float(row["n_ref"])
            if is_runaway(row.get("output") or "", row.get("gts") or "", n_ref):
                entry[0] += 1
                entry[2] += float(row["n_err"])
    return dict(counts)


def paired_bootstrap(a_counts, b_counts, draws=2000, seed=20261217):
    ids = sorted(set(a_counts) & set(b_counts))
    assert len(ids) == len(a_counts) == len(b_counts), "different utterance sets"
    a = np.array([a_counts[i][0] for i in ids])
    b = np.array([b_counts[i][0] for i in ids])
    ref = np.array([a_counts[i][1] for i in ids])
    assert np.array_equal(ref, np.array([b_counts[i][1] for i in ids])), "reference lengths differ"
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(draws):
        index = rng.integers(0, len(ids), len(ids))
        gains.append(1 - b[index].sum() / a[index].sum())
    return float(1 - b.sum() / a.sum()), float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


NOISY_SETS = ("ls_test_clean_seed0", "ls_test_other_seed0")
CLEAN_GUARDS = ("ls_test_clean_original", "ls_test_other_original", "urgent2024_clean")


def pooled(counts, sources):
    return {(source, i): value for source in sources for i, value in counts[source].items()}


def verdict(a, b, a_counts, b_counts):
    """Researcher rule (2026-12-17), all gains relative to control A.

    Main: LS noisy seed0 test-clean + test-other pooled (5,559 utterances), paired bootstrap.
    Valid needs point >= +1.5% and CI low > 0, and each subset point >= 0.
    Regression: CORAAL point < -1%; or LS clean / URGENT clean with CI high < 0 and point < -1%.
    Invalid: CI contains 0 or point < +1.5%, except CI spans 0 with point >= +1.5% -> pending.
    """
    point, low, high = paired_bootstrap(pooled(a_counts, NOISY_SETS), pooled(b_counts, NOISY_SETS))
    subsets = {s: gain(a[s], b[s]) for s in NOISY_SETS}
    regressions = []
    if "coraal" in a and "coraal" in b and gain(a["coraal"], b["coraal"]) < -0.01:
        regressions.append(f"coraal {gain(a['coraal'], b['coraal']):+.2%}")
    guards = {}
    for source in CLEAN_GUARDS:
        if source in a_counts and source in b_counts:
            guards[source] = paired_bootstrap(a_counts[source], b_counts[source])
            g_point, _, g_high = guards[source]
            if g_high < 0 and g_point < -0.01:
                regressions.append(f"{source} {g_point:+.2%}")
    detail = {"pooled": [point, low, high], "subsets": subsets, "guards": guards, "regressions": regressions}
    if regressions:
        return "退化（" + "，".join(regressions) + "）", detail
    if any(v < 0 for v in subsets.values()):
        return "无效（两个子集方向相反）", detail
    if point >= 0.015 and low > 0:
        return "有效", detail
    if point >= 0.015:
        return "待定（区间跨 0、点估计 ≥ +1.5%，需更多验证数据或多 seed）", detail
    return "无效（点估计 < +1.5% 或区间含 0）", detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True)
    parser.add_argument("--a", required=True)
    parser.add_argument("--a-label", default="A@400")
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--pred", action="append", default=[])
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()
    seed, control = load(arguments.seed), load(arguments.a)
    groups = dict(item.split("=", 1) for item in arguments.group)
    groups = {name: load(path) for name, path in groups.items()}
    summary = {"seed": seed, arguments.a_label: control, "groups": groups, "rows": {}}
    lines = []
    for name, wer in groups.items():
        lines.append(f"### {name}")
        lines.append(f"| 数据集 | 相对 seed | 相对 {arguments.a_label} |")
        lines.append("|---|---|---|")
        for source in [*SOURCES, *EXTRA]:
            if source in wer:
                versus_seed = fmt(seed[source], wer[source]) if source in seed else "—"
                versus_a = fmt(control[source], wer[source]) if source in control else "—"
                lines.append(f"| {source} | {versus_seed} | {versus_a} |")
        lines.append("")
        lines.append(f"| WERR = 1 − noisy/clean | seed | {arguments.a_label} | {name} | 相对 A 缩小 (pp) |")
        lines.append("|---|---|---|---|---|")
        for pair in PAIRS:
            values = [werr(x, pair) for x in (seed, control, wer)]
            if values[2] is None:
                continue
            cells = [f"{v:+.2%}" if v is not None else "—" for v in values]
            narrowing = f"{100 * (values[2] - values[1]):+.2f}" if values[1] is not None else "—"
            lines.append(f"| {pair} | {cells[0]} | {cells[1]} | {cells[2]} | {narrowing} |")
        lines.append("")
        summary["rows"][name] = {"werr": {pair: werr(wer, pair) for pair in PAIRS}}
    predictions = dict(item.split("=", 1) for item in arguments.pred)
    if "A" in predictions:
        a_counts = utterance_counts(predictions["A"])
        for name, path in predictions.items():
            if name == "A":
                continue
            counts = utterance_counts(path)
            lines.append(f"配对 bootstrap（{name} 相对 {arguments.a_label}，句子级，2000 次）：")
            for source in (
                "ls_test_clean_seed0",
                "ls_test_other_seed0",
                "ls_test_clean_original",
                "ls_test_other_original",
            ):
                if source in counts and source in a_counts:
                    point, low, high = paired_bootstrap(a_counts[source], counts[source])
                    lines.append(f"- {source}: {point:+.2%} [{low:+.2%}, {high:+.2%}]")
                    summary["rows"].setdefault(name, {}).setdefault("bootstrap", {})[source] = [point, low, high]
            if name in groups and all(s in counts and s in a_counts for s in NOISY_SETS):
                label, detail = verdict(control, groups[name], a_counts, counts)
                point, low, high = detail["pooled"]
                lines.append(f"- LS noisy seed0 合并（5,559 条）: {point:+.2%} [{low:+.2%}, {high:+.2%}]")
                lines.append(f"判定（相对 {arguments.a_label}，Researcher 规则）：{label}")
                summary["rows"].setdefault(name, {})["verdict"] = {"label": label, **detail}
            lines.append("")
    if predictions:
        tables = {name: runaway_counts(path) for name, path in predictions.items()}
        sources = sorted({source for table in tables.values() for source in table})
        names = list(tables)
        lines.append(f"重复失控条数（判据：{RUNAWAY_RULE}；格式 条数/总条数，括号内为这些句子上的错误词数）：")
        lines.append("| 数据集 | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for source in sources:
            cells = []
            for name in names:
                runaway, total, errors = tables[name].get(source, [0, 0, 0.0])
                cells.append(f"{runaway}/{total}（{errors:.0f}）" if total else "—")
            lines.append(f"| {source} | " + " | ".join(cells) + " |")
        summary["runaway"] = {"rule": RUNAWAY_RULE, "counts": tables}
        lines.append("")
    print("\n".join(lines))
    if arguments.json:
        json.dump(summary, open(arguments.json, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
