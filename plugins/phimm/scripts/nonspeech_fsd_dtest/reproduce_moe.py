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
"""Reproduce the MoE ``sr_en-US_lid2`` FSD SER with verl runs, utterance by utterance.

Two scoring rules, both from ``recipe.phimm.reward.asr_eval``:
  * ``nse``: ``non_speech_eval`` default (any cleaned output is an error);
  * ``si``:  ``non_speech_eval(si_empty=True)`` (SpeechInsights rule: punctuation-only or en-US filler-only output
    is empty; this is what the MoE dashboard SER uses).

Step 1 checks that the ``si`` rule reproduces the SpeechInsights per-utterance decision on the MoE outputs
(``si_emptytx_ins.json`` from extract_si.py). Step 2 compares each verl run with the MoE lid2 outputs.

  python reproduce_moe.py --moe-dir tmp/nonspeech_fsd/lid2 \\
      --run "V4A=tmp/nonspeech_fsd/verl_v4a.tsv.gz:v4a" \\
      --run "42000=tmp/nonspeech_fsd/verl_42000.tsv.gz:seed" \\
      --run "V4A 8k resample_poly=tmp/nonspeech_fsd/verl_v4a_8k_rp.tsv.gz:v4a"

``--run`` is ``label=<validate.py export tsv.gz>:<MoE model key (seed = 42000, v4a = RL/2289)>``.
"""

import argparse
import json
import sys
from pathlib import Path

import analyze as an
import validate as va

SETS = {"nonspeech_fsd": "", "nonspeech_fsd_8k": "_8k"}


def scorers():
    sys.path.insert(0, str(an.REPO / "plugins" / "phimm" / "src"))
    from recipe.phimm.reward.asr_eval import non_speech_eval, si_empty

    return {"nse": lambda t: non_speech_eval(t, "")["n_err"], "si": lambda t: int(not si_empty(t))}


def check_si(moe_dir, score):
    rows = []
    path = moe_dir / "si_emptytx_ins.json"
    if not path.exists():
        return rows
    si = json.load(open(path, encoding="utf-8"))
    for m, label in (("seed", "42000"), ("v4a", "V4A(MoE)")):
        hyp = an.load_tsv(moe_dir / f"{m}_wer.tsv")
        ref = {u: int(v[0] > 0) for u, v in si[m].items()}
        mine = {u: score(hyp[u]) for u in ref}
        rows.append(
            [
                label,
                f"{sum(ref.values()):,}",
                f"{sum(mine.values()):,}",
                an.pct(sum(mine[u] == ref[u] for u in ref), len(ref)),
            ]
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moe-dir", type=Path, default=an.REPO / "tmp" / "nonspeech_fsd" / "lid2")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--show", type=int, default=10, help="differing utterances listed per run and data_source")
    args = ap.parse_args()
    sc = scorers()
    pct = an.pct

    print("## SI 判空规则核对（MoE lid2 输出 vs SpeechInsights 逐条结果，16k）\n")
    print(an.table(["模型", "SI 误输出条数", "规则判出条数", "逐条一致率"], check_si(args.moe_dir, sc["si"])), "\n")

    rows, diffs = [], []
    for spec in args.run:
        label, rest = spec.split("=", 1)
        path, moe = rest.rsplit(":", 1)
        run = va.load_run(path)
        for ds, sfx in SETS.items():
            if ds not in run:
                continue
            moe_hyp = an.load_tsv(args.moe_dir / f"{moe}{sfx}_wer.tsv")
            cur = {u: va.hyp_text(v[1]) for u, v in run[ds].items()}
            ids = sorted(set(cur) & set(moe_hyp))
            n = len(ids)
            for rule in ("si", "nse"):
                a = {u: sc[rule](cur[u]) for u in ids}
                b = {u: sc[rule](moe_hyp[u]) for u in ids}
                na, nb = sum(a.values()), sum(b.values())
                only_new = [u for u in ids if a[u] and not b[u]]
                only_moe = [u for u in ids if b[u] and not a[u]]
                rows.append(
                    [
                        label,
                        ds,
                        rule,
                        f"{pct(nb, n)}（{nb:,}）",
                        f"{pct(na, n)}（{na:,}）",
                        f"{na - nb:+,}",
                        pct(sum(a[u] == b[u] for u in ids), n),
                        len(only_new),
                        len(only_moe),
                    ]
                )
                if rule == "si":
                    for tag, sel in (("只有新链路", only_new), ("只有 MoE", only_moe)):
                        for u in sel[: args.show]:
                            diffs.append([label, ds, tag, u, f"`{cur[u][:40]}`", f"`{moe_hyp[u][:40]}`"])
    print("## MoE vs 新链路\n")
    header = [
        "运行",
        "data_source",
        "口径",
        "MoE",
        "新链路",
        "差（条）",
        "逐条一致率",
        "只有新链路非空",
        "只有 MoE 非空",
    ]
    print(an.table(header, rows), "\n")
    print(f"## SI 口径下的差异（每组最多 {args.show} 条）\n")
    print(an.table(["运行", "data_source", "方向", "uuid", "新链路输出", "MoE 输出"], diffs))


if __name__ == "__main__":
    main()
