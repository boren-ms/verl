import importlib.metadata
import importlib.util
import json
from pathlib import Path

import nltk

result = {name: importlib.util.find_spec(name) is not None for name in ("nltk", "wordfreq", "rapidfuzz")}

for name, action in {
    "pos": lambda: nltk.pos_tag(["medical", "process"]),
    "wordnet": lambda: next(nltk.corpus.wordnet.all_lemma_names(pos="n")),
}.items():
    try:
        result[name] = action()
    except LookupError:
        result[name] = "资源缺失"
for name, path in {
    "eer": "/tmp/eer-history-keyword-oracle-20261215/v3.jsonl",
    "openlong": "/tmp/hotword-route-20261215/earnings21.jsonl",
}.items():
    row = json.loads(Path(path).open().readline())
    detail = json.loads(row["asr_detail"])
    result[name] = {"keys": list(row), "detail_keys": list(detail), "extra_keys": list(detail["extra_info"])}
    if "context_audit" in detail:
        result[name]["context_audit"] = detail["context_audit"][:2]
print(json.dumps(result, ensure_ascii=False, indent=2))
