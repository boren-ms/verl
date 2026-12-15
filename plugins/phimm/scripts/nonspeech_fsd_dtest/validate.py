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
"""Compare verl eval_nonspeech_fsd runs with the historical MoE outputs.

Step 1 (on the GPU node, after the eval): export compact per-utterance rows
from ``/root/checkpoints/v2611_eval/<experiment>/val_data_gen/*.jsonl``::

    python validate.py export --gen-dir <val_data_gen dir> --output <run>.tsv.gz

Step 2 (locally): compare runs (A = seed, B = V4A) with the MoE TSVs::

    python validate.py compare --seed s3_15.tsv.gz --v4a v4a.tsv.gz \\
        --data-dir tmp/nonspeech_fsd --moe-dir tmp/nonspeech_fsd/lid2

``--data-dir`` holds the MoE lid1 files used by analyze.py; ``--moe-dir`` holds
``{seed,v4a}{,_8k}_wer.tsv`` from the MoE ``sr_en-US_lid2`` results (language
hint, the protocol eval_nonspeech_fsd.yaml uses).

The MoE seed is s2-data-v3.9.3.1/42000 (a different checkpoint from s3/15);
the MoE V4A (s2-data-v3.9.3.1-RL/2289) has the same weights as the verl V4A.
"""

import argparse
import collections
import csv
import glob
import gzip
import json
import sys
from pathlib import Path

import analyze as an

MOE_8K = {"seed": "seed_8k_diag.json", "v4a": "v4a_8k_diag.json"}
PHRASES = ["شكرا", "موسيقى", "Xbox", "Agora, o que é que eu vou fazer", "A bolsa de Madrid", "Vielen Dank", "mae'r dŵr"]


def export(gen_dir, output):
    rows = 0
    with gzip.open(output, "wt", encoding="utf-8", newline="") as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        for f in sorted(glob.glob(f"{gen_dir}/*.jsonl")):
            for line in open(f, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                det = r["asr_detail"] if isinstance(r["asr_detail"], dict) else json.loads(r["asr_detail"])
                raw = det.get("segment_outputs") or [r["output"]]
                w.writerow(
                    [
                        r["asr_data_source"],
                        det["extra_info"]["id"],
                        int(r["n_err"]),
                        json.dumps(r["output"]),
                        json.dumps(raw),
                    ]
                )
                rows += 1
    print(f"{rows} rows -> {output}")


def load_run(path):
    csv.field_size_limit(sys.maxsize)
    out = collections.defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for ds, uid, n_err, output, *raw in csv.reader(f, delimiter="\t"):
            out[ds][uid] = (int(n_err), json.loads(output), json.loads(raw[0]) if raw else None)
    return out


def hyp_text(output):
    from recipe.phimm.reward.asr_response import get_hyp_text

    return get_hyp_text(output)


def compare(args):
    sys.path.insert(0, str(an.REPO / "plugins" / "phimm" / "src"))
    from recipe.phimm.reward.asr_eval import non_speech_eval

    def nse(text):
        return non_speech_eval(text, "")["n_err"]

    runs = {"seed": load_run(args.seed), "v4a": load_run(args.v4a)}
    sets = {"nonspeech_fsd": "", "nonspeech_fsd_8k": "_8k"}
    # MoE lid2 = language hint (same protocol as eval_nonspeech_fsd.yaml); lid1 = model detects the language.
    lid2 = {(m, ds): an.load_tsv(args.moe_dir / f"{m}{sfx}_wer.tsv") for m in an.MODELS for ds, sfx in sets.items()}
    lid1 = {m: an.load_tsv(args.data_dir / f"{m}_wer.tsv") for m in an.MODELS}
    lid1_8k = {m: json.load(open(args.data_dir / MOE_8K[m])) for m in MOE_8K}
    dur = an.load_durations(args.data_dir / "seed_gen.txt")
    labels = an.load_labels(args.labels)
    pct = an.pct

    print("# 非语音 FSD：verl 新链路验证（validate.py 输出）\n")
    print(
        "A = s3/15（PROD seed，新链路），B = V4A（新链路）。MoE 旧结果：42000 = s2-data-v3.9.3.1/42000，"
        "V4A(MoE) = s2-data-v3.9.3.1-RL/2289（与新链路 V4A 权重相同）。lid2 = 带语种提示（与新链路相同），"
        "lid1 = 不给语种提示（Detect the language and transcribe…）。全部用 non_speech_eval 判错。\n"
    )

    print("## 1. SER\n")
    rows = []
    for ds, sfx in sets.items():
        n = len(runs["seed"][ds])
        e = {m: sum(v[0] for v in runs[m][ds].values()) for m in runs}
        old2 = {m: sum(nse(h) for h in lid2[(m, ds)].values()) for m in an.MODELS}
        if sfx:
            old1 = {m: f"{pct(lid1_8k[m]['empty_reference_with_hypothesis_count'], n)}*" for m in an.MODELS}
        else:
            old1 = {m: pct(sum(nse(h) for h in lid1[m].values()), n) for m in an.MODELS}
        rows.append(
            [
                ds,
                old1["seed"],
                pct(old2["seed"], n),
                old1["v4a"],
                pct(old2["v4a"], n),
                f"{pct(e['seed'], n)}（{e['seed']:,}）",
                f"{pct(e['v4a'], n)}（{e['v4a']:,}）",
                an.gain(e["seed"], e["v4a"]),
            ]
        )
    print(
        table(
            [
                "data_source",
                "42000 lid1",
                "42000 lid2",
                "V4A(MoE) lid1",
                "V4A(MoE) lid2",
                "s3/15（新）",
                "V4A（新）",
                "收益 1-B/A",
            ],
            rows,
        )
    )
    print("\n\\* 8k lid1 只有 MoE 诊断里的“去标点后有输出”条数，没有逐条输出。\n")

    print("## 2. 逐条对比\n")
    rows = []
    pairs = [
        ("V4A 新 vs V4A(MoE) lid2（同权重同协议）", "v4a", "nonspeech_fsd", lid2[("v4a", "nonspeech_fsd")]),
        ("V4A 新 vs V4A(MoE) lid2，8k", "v4a", "nonspeech_fsd_8k", lid2[("v4a", "nonspeech_fsd_8k")]),
        ("V4A 新 vs V4A(MoE) lid1（同权重，不同提示）", "v4a", "nonspeech_fsd", lid1["v4a"]),
        ("s3/15 新 vs 42000 lid2（不同模型）", "seed", "nonspeech_fsd", lid2[("seed", "nonspeech_fsd")]),
        ("s3/15 新 vs 42000 lid2，8k（不同模型）", "seed", "nonspeech_fsd_8k", lid2[("seed", "nonspeech_fsd_8k")]),
    ]
    for name, m, ds, ref in pairs:
        cur = runs[m][ds]
        ids = sorted(set(cur) & set(ref))
        a = {u: cur[u][0] for u in ids}
        b = {u: nse(ref[u]) for u in ids}
        exact = sum(an.strip_punct(hyp_text(cur[u][1])).lower() == an.strip_punct(ref[u]).lower() for u in ids)
        rows.append(
            [
                name,
                f"{len(ids):,}",
                pct(sum(a[u] == b[u] for u in ids), len(ids)),
                pct(exact, len(ids)),
                sum(a[u] and b[u] for u in ids),
                sum(a[u] and not b[u] for u in ids),
                sum(b[u] and not a[u] for u in ids),
            ]
        )
    print(
        table(
            ["对比", "条数", "空/非空一致率", "去标点文本完全一致率", "两边都非空", "只有新链路非空", "只有 MoE 非空"],
            rows,
        ),
        "\n",
    )
    ref = lid2[("v4a", "nonspeech_fsd_8k")]
    cur = runs["v4a"]["nonspeech_fsd_8k"]
    diff = collections.Counter(
        (
            an.strip_punct(ref[u])[:20],
            "<nonspeech>" if "<nonspeech>" in (cur[u][2] or []) else an.strip_punct(hyp_text(cur[u][1]))[:20],
        )
        for u in cur
        if nse(ref[u]) and not cur[u][0]
    )
    print(
        "8k 上“只有 MoE 非空”的常见情况（MoE 输出 → 新链路输出）："
        + "、".join(f"`{a}`→`{b}` {c}" for (a, b), c in diff.most_common(8))
        + "\n"
    )

    print("## 3. 常见输出（16k，去标点后）\n")
    for m, label in (("seed", "s3/15 新"), ("v4a", "V4A 新")):
        texts = [an.strip_punct(hyp_text(v[1])) for v in runs[m]["nonspeech_fsd"].values()]
        top = collections.Counter(t for t in texts if t).most_common(args.top)
        print(f"{label}：" + "、".join(f"`{t[:60]}` {c}" for t, c in top) + "\n")
    rows = []
    for p in PHRASES:
        old1 = [sum(p.lower() in h.lower() for h in lid1[m].values()) for m in an.MODELS]
        old2 = [sum(p.lower() in h.lower() for h in lid2[(m, "nonspeech_fsd")].values()) for m in an.MODELS]
        cnt = [sum(p.lower() in hyp_text(v[1]).lower() for v in runs[m]["nonspeech_fsd"].values()) for m in runs]
        rows.append([f"`{p}`", old1[0], old2[0], old1[1], old2[1], cnt[0], cnt[1]])
    print(
        table(["包含", "42000 lid1", "42000 lid2", "V4A(MoE) lid1", "V4A(MoE) lid2", "s3/15（新）", "V4A（新）"], rows),
        "\n",
    )

    err = {m: {u: v[0] for u, v in runs[m]["nonspeech_fsd"].items()} for m in runs}
    old_err = {u: nse(h) for u, h in lid2[("seed", "nonspeech_fsd")].items()}

    def rate_rows(groups):
        rows = []
        for name, sel in groups:
            a = sum(err["seed"][u] for u in sel)
            b = sum(err["v4a"][u] for u in sel)
            o = sum(old_err[u] for u in sel)
            rows.append([name, f"{len(sel):,}", pct(o, len(sel)), pct(a, len(sel)), pct(b, len(sel)), an.gain(a, b)])
        return rows

    print("## 4. 时长切片（16k）\n")
    groups = [(name, [u for u in err["seed"] if lo <= dur[u] < hi]) for lo, hi, name in an.DUR_BINS]
    print(table(["时长", "条数", "42000 lid2", "s3/15（新）", "V4A（新）", "收益"], rate_rows(groups)), "\n")

    print("## 5. FSD 类别与环境声子集（16k）\n")
    labeled = [u for u in err["seed"] if u in labels]
    env = [u for u in labeled if labels[u] & an.ENV_LABELS and not labels[u] & an.VOICE_LABELS]
    groups = [("已标注部分整体", labeled), ("环境声子集", env)]
    groups += [(c, [u for u in labeled if c in labels[u]]) for c in args.classes]
    print(table(["子集", "条数", "42000 lid2", "s3/15（新）", "V4A（新）", "收益"], rate_rows(groups)))


def table(header, rows):
    return an.table(header, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--gen-dir", required=True)
    e.add_argument("--output", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--seed", type=Path, required=True)
    c.add_argument("--v4a", type=Path, required=True)
    c.add_argument("--data-dir", type=Path, default=an.REPO / "tmp" / "nonspeech_fsd", help="MoE lid1 outputs")
    c.add_argument("--moe-dir", type=Path, default=an.REPO / "tmp" / "nonspeech_fsd" / "lid2", help="MoE lid2 outputs")
    c.add_argument("--labels", type=Path, default=an.HERE / "uuid_labels.tsv")
    c.add_argument("--top", type=int, default=15)
    c.add_argument(
        "--classes",
        nargs="*",
        default=[
            "Burping_and_eructation",
            "Singing",
            "Bark",
            "Cat",
            "Human_voice",
            "Breathing",
            "Laughter",
            "Thunder",
            "Rain",
            "Bird_vocalization_and_bird_call_and_bird_song",
            "Stream",
        ],
    )
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.gen_dir, args.output)
    else:
        compare(args)


if __name__ == "__main__":
    main()
