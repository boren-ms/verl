import json
from collections import Counter
from pathlib import Path

from scripts.e22_hard_segs.analyze import rows
from scripts.e22_hard_segs.bridge_audit import BASELINE, ENGLISH, LONG, detail, reference_key
from scripts.e22_hard_segs.bridge_complete import SUBMISSION, WORK


def audio_key(info):
    return json.dumps(info.get("audio_path"), sort_keys=True)


def reference(info):
    value = {key: info.get(key) for key in ("data_source", "audio_path", "prompt", "reward_model", "extra_info")}
    value["asr_segments"] = [{key: value for key, value in segment.items() if key != "audio"}
                             for segment in info["asr_segments"]]
    return value


def differences(first, second, path=""):
    if first == second:
        return []
    if isinstance(first, dict) and isinstance(second, dict):
        result = []
        for key in sorted(set(first) | set(second)):
            if (key in first) != (key in second):
                result.append({"path": path + "." + key + ".__presence__",
                               "baseline": str(first.get(key, "<absent>"))[:300],
                               "candidate": str(second.get(key, "<absent>"))[:300]})
            else:
                result.extend(differences(first[key], second[key], path + "." + key))
        return result
    return [{"path": path, "baseline": str(first)[:300], "candidate": str(second)[:300]}]


def without_nulls(value):
    if isinstance(value, dict):
        return {key: without_nulls(child) for key, child in value.items() if child is not None}
    if isinstance(value, list):
        return [without_nulls(child) for child in value]
    return value


def main():
    report = {}
    destination = WORK / "identity-pairs"
    destination.mkdir(exist_ok=True)
    for source in LONG + ENGLISH:
        first = [detail(row) for row in rows(BASELINE + source + "/0.jsonl")]
        second = [detail(row) for row in rows(Path("/root/checkpoints/v2611_eval") / SUBMISSION / "val_data_gen" / source / "0.jsonl")]
        baseline = {audio_key(info): info for info in first}
        candidate = {audio_key(info): info for info in second}
        assert len(baseline) == len(first) and len(candidate) == len(second)
        missing = set(baseline) - set(candidate)
        extra = set(candidate) - set(baseline)
        counts = Counter()
        examples = []
        pairs = {}
        for key in sorted(set(baseline) & set(candidate)):
            first_reference = reference(baseline[key])
            second_reference = reference(candidate[key])
            found = differences(first_reference, second_reference)
            comparable_first = without_nulls(first_reference)
            comparable_second = without_nulls(second_reference)
            if source == "spgispeech_clean":
                comparable_first.pop("prompt")
                comparable_second.pop("prompt")
                comparable_first["reward_model"].pop("gt_output")
                comparable_second["reward_model"].pop("gt_output")
            assert comparable_first == comparable_second, (source, key, found)
            pairs[reference_key(candidate[key])] = reference_key(baseline[key])
            counts.update(item["path"] for item in found)
            if found and len(examples) < 2:
                examples.append({"audio_key": key[:300], "differences": found})
        report[source] = {"baseline": len(first), "candidate": len(second), "missing_audio": len(missing),
                          "extra_audio": len(extra), "changed_fields": dict(counts), "examples": examples,
                          "identical_reference_keys": len({reference_key(info) for info in first} &
                                                          {reference_key(info) for info in second})}
        assert not missing and not extra and len(pairs) == len(set(pairs.values())) == len(first)
        (destination / (source + ".json")).write_text(json.dumps(pairs))
        print(json.dumps({source: report[source]}, ensure_ascii=False), flush=True)
        (WORK / "identity-diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
