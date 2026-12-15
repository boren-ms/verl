import json
import time

import blobfile as bf

from scripts.e22_hard_segs.bridge_audit import BASELINE, ENGLISH, LONG, corpus_counts, loaded
from scripts.e22_hard_segs.bridge_complete import DESTINATION, WORK
from scripts.e22_hard_segs.filter_selected import scorer_provenance
from scripts.e22_hard_segs.frozen_scorer import provenance


def cache_provenance(scorer):
    current = scorer_provenance()
    result = provenance() if scorer == "e7" else current
    result = {key: value for key, value in result.items() if key != "git_commit"}
    response_hashes = {path: value for path, value in current["source_sha256"].items() if path.endswith("asr_response.py")}
    return {"definition": result, "packages": current["packages"], "hyp_extraction": response_hashes,
            "scorer": scorer, "baseline": BASELINE}


def main():
    destination = WORK / "baseline-cache"
    destination.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    for source in LONG + ENGLISH:
        population = loaded(BASELINE + source + "/0.jsonl")
        population = {key: population[key] for key in sorted(population)}
        for scorer in ("e7", "current"):
            scoring_started = time.monotonic()
            counts = corpus_counts(population, workers=4, scorer=scorer, keep_parent_counts=True)
            result = {"provenance": cache_provenance(scorer), "source": source,
                      "parent_counts": dict(zip(population, counts["rescored_parent_counts"], strict=True)),
                      "counts": counts["rescored_dsi"], "wer": counts["rescored_wer"],
                      "scoring_seconds": time.monotonic() - scoring_started,
                      "elapsed_seconds": time.monotonic() - started}
            path = destination / (source + "-" + scorer + ".json")
            path.write_text(json.dumps(result, ensure_ascii=False))
            bf.copy(str(path), DESTINATION + "baseline-cache/" + path.name, overwrite=True)
            print(json.dumps({key: value for key, value in result.items() if key != "parent_counts"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
