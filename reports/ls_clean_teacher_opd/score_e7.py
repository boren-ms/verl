"""冻结 E7（bbd5f52d3）离线重打分：只重算 normalizer + WER，不重解码。

用法::

    E7=/tmp/e7; mkdir -p $E7/e7norm
    for f in $(git ls-tree --name-only bbd5f52d3 plugins/phimm/src/recipe/phimm/utils/open_asr_normalizer/); do
        git show bbd5f52d3:$f > $E7/e7norm/$(basename $f); done
    git show bbd5f52d3:plugins/phimm/src/recipe/phimm/reward/asr_response.py > $E7/e7_asr_response.py
    E7_DIR=$E7 python score_e7.py --cache x.jsonl          # 逐文件打分并缓存（长音频较慢）
    E7_DIR=$E7 python score_e7.py OUT.json BASE=base.jsonl NAME=x.jsonl [NAME=y.jsonl ...]

第一个是基线；其余每组都对基线算收益（1 − B/A）和句子级配对 bootstrap。
"""

import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import kaldialign
import numpy as np

HERE = Path(os.environ.get("E7_DIR", Path(__file__).resolve().parent))
MANIFEST = {
    "e7_asr_response.py": "b1e23dab37d1f3237f999c9f6bc5c79ca1fbb83c4777ba48878744c50f07753b",
    "e7norm/hf_english_normalizer.py": "68441469a80a2de038badac297d46df0e20b678daaa95e737968964b6a175689",
    "e7norm/normalizer.py": "87e1945dab7d7c3c491588dfffcf81924063cbc5839775e72bf2276d3606a3a6",
    "e7norm/english_abbreviations.py": "c54e6c37649c1a878630d11ccc96fac7c578f11b937cf01b9d93a38db77bd3a0",
    "e7norm/__init__.py": "4405f00c552886d322fedad66046edffc9f8991b18561b3744bf4368bbb4c5a5",
}
for rel, digest in MANIFEST.items():
    assert hashlib.sha256((HERE / rel).read_bytes()).hexdigest() == digest, rel
sys.path.insert(0, str(HERE))
from e7norm.hf_english_normalizer import _HFEnglishTextNormalizer  # noqa: E402

spec = importlib.util.spec_from_file_location("e7_asr_response", HERE / "e7_asr_response.py")
response = importlib.util.module_from_spec(spec)
spec.loader.exec_module(response)
normalize = _HFEnglishTextNormalizer()

SHORT = [
    "ls_test_clean_original",
    "ls_test_clean_seed0",
    "ls_test_other_original",
    "ls_test_other_seed0",
    "urgent2024_clean",
    "urgent2024",
]
LONG = ["earnings21", "earnings22", "coraal"]
PAIRS = {
    "LS test-clean": ("ls_test_clean_original", "ls_test_clean_seed0"),
    "LS test-other": ("ls_test_other_original", "ls_test_other_seed0"),
    "URGENT": ("urgent2024_clean", "urgent2024"),
}


def score(path):
    cache = Path(str(path) + ".e7cache.json")
    if cache.exists():
        return {src: {k: tuple(v) for k, v in rows.items()} for src, rows in json.loads(cache.read_text()).items()}
    out = defaultdict(dict)
    for line in open(path):
        row = json.loads(line)
        source = row["asr_data_source"]
        if source not in SHORT + LONG:
            continue
        detail = json.loads(row["asr_detail"])
        extra = detail.get("extra_info") or {}
        key = extra.get("parent_audio_path") or extra.get("id") or detail.get("audio_path")
        assert key not in out[source], (source, key)
        truth = detail["reward_model"]["ground_truth"]
        hyp = response.get_hyp_text(detail["segment_outputs"], version=2609)
        ref_words = tuple(normalize(truth.strip()).split())
        hyp_words = tuple(normalize(hyp.strip()).split())
        c = kaldialign.batch_error_rate([ref_words], [hyp_words], merge_compounds=True)
        out[source][key] = (int(c["total"]), max(int(c["ref_len"]), 1))
    cache.write_text(json.dumps(out))
    return out


def rate(m):
    return 100 * m[:, 0].sum() / m[:, 1].sum()


def main():
    if sys.argv[1] == "--cache":
        score(sys.argv[2])
        return
    out_path = Path(sys.argv[1])
    runs = [arg.split("=", 1) for arg in sys.argv[2:]]
    scored = {name: score(path) for name, path in runs}
    base_name = runs[0][0]
    base = scored[base_name]
    result = {
        "scorer_commit": "bbd5f52d382db91b521a79b665b41bbcfa49efed",
        "baseline": base_name,
        "wer": {},
        "vs_base": {},
    }
    for name, s in scored.items():
        wer = {src: rate(np.array(list(s[src].values()), dtype=float)) for src in SHORT + LONG if src in s}
        wer["openlong_macro"] = float(np.mean([wer[d] for d in LONG]))
        wer["werr"] = {p: 1 - wer[n] / wer[c] for p, (c, n) in PAIRS.items()}
        result["wer"][name] = wer
    rng = np.random.default_rng(20261217)
    for name, s in scored.items():
        if name == base_name:
            continue
        mats = {}
        for src in SHORT + LONG:
            keys = sorted(base[src])
            assert keys == sorted(s[src]), src
            mats[src] = np.array([[base[src][k][0], s[src][k][0], base[src][k][1]] for k in keys], dtype=float)
        mats["ls_noisy_pooled"] = np.concatenate([mats["ls_test_clean_seed0"], mats["ls_test_other_seed0"]])
        res = {}
        for src, m in mats.items():
            point = 1 - m[:, 1].sum() / m[:, 0].sum()
            draws = []
            for _ in range(2000):
                b = m[rng.integers(0, len(m), len(m))]
                draws.append(1 - b[:, 1].sum() / b[:, 0].sum())
            res[src] = {
                "A": 100 * m[:, 0].sum() / m[:, 2].sum(),
                "B": 100 * m[:, 1].sum() / m[:, 2].sum(),
                "gain": point,
                "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
                "n": len(m),
            }
        a_ol = np.mean([res[d]["A"] for d in LONG])
        b_ol = np.mean([res[d]["B"] for d in LONG])
        res["openlong_macro"] = {"A": a_ol, "B": b_ol, "gain": 1 - b_ol / a_ol}
        result["vs_base"][name] = res
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    for name, res in result["vs_base"].items():
        print(f"### {name} vs {base_name}（E7）")
        for src, r in res.items():
            ci = r.get("ci95")
            ci_s = f" [{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci else ""
            print(f"| {src} | WER {r['A']:.4f} → {r['B']:.4f}（收益 {r['gain']:+.2%}）{ci_s} |")
    for name, w in result["wer"].items():
        print(name, "WERR", {k: f"{v:+.2%}" for k, v in w["werr"].items()})


if __name__ == "__main__":
    main()
