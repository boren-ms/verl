import importlib.metadata
import importlib.util
import json
import os
import platform
import sys

result = {"node": platform.node(), "python": platform.python_version(), "NLTK_DATA": os.getenv("NLTK_DATA")}
result["packages"] = {}
for name in ("nltk", "wordfreq", "rapidfuzz"):
    result["packages"][name] = importlib.metadata.version(name) if importlib.util.find_spec(name) else None
try:
    import nltk
    from rapidfuzz.distance import Levenshtein
    from wordfreq import zipf_frequency

    result["pos"] = nltk.pos_tag(["medical", "process"])
    result["wordnet"] = "process" in set(nltk.corpus.wordnet.all_lemma_names(pos="n"))
    result["wordfreq_probe"] = zipf_frequency("process", "en")
    result["rapidfuzz_probe"] = Levenshtein.distance("process", "process")
except (LookupError, ImportError, OSError) as error:
    result["resource_error"] = type(error).__name__
expected = {"nltk": "3.9.2", "wordfreq": "3.1.1", "rapidfuzz": "3.14.3"}
result["ready"] = (
    result["packages"] == expected
    and result.get("wordnet", False)
    and "pos" in result
    and result.get("wordfreq_probe", 0) > 0
    and result.get("rapidfuzz_probe") == 0
)
print(json.dumps(result, ensure_ascii=False, indent=2))
sys.exit(0 if result["ready"] else 1)
