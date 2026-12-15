"""复算来源、真实 prompt、token 极值与 R2/R4 回归。"""

import gzip
import hashlib
import json
import pickle
from pathlib import Path

from bias_sim import CONFIGS, PREVIOUS, ROOT, SOURCE, baseline_tables, load_context, name


def load_json(path):
    return json.loads(path.read_text())


def main():
    from tokenizers import Tokenizer

    context = load_context()
    tokenizer_path = Path("/tmp/hotword-route-20261215/tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path / "tokenizer.json"))
    audit = {"状态": "通过", "源码SHA256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "最大表来源": [], "基线回归": [], "tokenizer文件": {}}
    for path in sorted(tokenizer_path.glob("*")):
        if path.is_file() and path.name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            audit["tokenizer文件"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    comparison = load_json(PREVIOUS / "tokenizer-comparison.json")
    for model in ("v3", "Step40"):
        assert comparison[model]["core_files_identical"]
        for filename, digest in audit["tokenizer文件"].items():
            assert comparison[model]["files"][filename]["sha256"] == comparison[model]["files"][filename]["v2d_sha256"] == digest
    for suite in ("eer", "openlong"):
        summary = load_json(ROOT / (suite + "-summary.json"))
        previous = load_json(PREVIOUS / (suite + "-summary-v2.json"))
        with gzip.open(ROOT / (suite + "-maxima.json.gz"), "rt") as stream:
            maxima = json.load(stream)
        with gzip.open(PREVIOUS / (suite + "-prepared.pkl.gz"), "rb") as stream:
            records, mapping, stopwords = pickle.load(stream)
        by_id = {(record["dataset"], record["id"]): record for record in records}
        for scope, settings in summary["datasets"].items():
            for rule in ("R2", "R4"):
                original = previous["datasets"][scope]["stream/" + rule]
                actual = settings[rule]
                fields = ("errors", "denominator", "entries", "correct_entries", "wrong_entries", "display_correct_entries", "fixed_strict", "fixed_loose", "covered_strict", "covered_loose", "max_entries", "prompts", "observed_wrong_copies")
                for field in fields:
                    assert actual.get(field, 0) == original.get(field, 0), (suite, scope, rule, field, actual.get(field), original.get(field))
                if suite == "eer":
                    assert actual["generated_covered"] == original["generated_covered"]
                audit["基线回归"].append(dict(suite=suite, scope=scope, rule=rule, 匹配字段数=len(fields)))
            for key, maximum in maxima[scope].items():
                table = maximum["max_token_table"]
                record = by_id[table["dataset"], table["recording"]]
                segment = table["segment"]
                if key.startswith("bias"):
                    history, cap = next((history, cap) for history, cap in CONFIGS if name(history, cap) == key)
                    state = context.ContextPrompt("bias", max_history=history, max_terms=cap)
                    for response in record["raw"][:segment]:
                        state.observe(response)
                    assert state.prompt == table["prompt"]
                    assert list(state.terms) == [item["display"] for item in table["table"]]
                    legal = {term for response in record["raw"][max(0, segment - history):segment] for term in context._bias_terms(response, state.excluded_words, state.filter_numbers)}
                    assert all(term in legal for term in state.terms)
                else:
                    legal = baseline_tables(record)[segment][key]
                    assert legal == [(item["key"], item["display"]) for item in table["table"]]
                actual_tokens = len(tokenizer.encode(table["prompt"], add_special_tokens=False).ids)
                assert actual_tokens == maximum["max_tokens"] == settings[key]["max_tokens"]
                assert maximum["max_entries"] == settings[key]["max_entries"]
                audit["最大表来源"].append(dict(suite=suite, scope=scope, setting=key, recording=table["recording"], segment=segment, tokens=actual_tokens, 状态="来源与原生prompt一致"))
        for scope, denominators in (("v3", (161, 283, 73)), ("A", (187, 313, 108))) if suite == "eer" else (("OpenLong", (24671, 24671, None)),):
            for key, item in summary["datasets"][scope].items():
                assert (item["oracle_strict"], item["oracle_loose"]) == denominators[:2]
                assert item["covered_strict"] <= item["oracle_strict"]
                assert item["covered_loose"] <= item["oracle_loose"]
                assert item["display_correct_entries"] <= item["entries"]
                if suite == "eer":
                    assert item["generated_oracle"] == denominators[2]
                    assert item["generated_covered"] <= denominators[2]
                if key.startswith("bias"):
                    assert item["correct_entries"] == item["display_correct_entries"]
                    assert item["entries"] == item["correct_entries"] + item["wrong_entries"]
    write_path = ROOT / "validation.json"
    write_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print("审计通过", len(audit["基线回归"]), "组基线", len(audit["最大表来源"]), "组真实表")


if __name__ == "__main__":
    main()
