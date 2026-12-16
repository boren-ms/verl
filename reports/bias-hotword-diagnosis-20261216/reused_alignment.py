import argparse
import csv
import difflib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf

from recipe.phimm.reward import asr_inhouse_measure as measure
from recipe.phimm.reward.asr_response import get_hyp_text

DATASETS = ("banking", "medical", "shiproom", "product", "meetings")
ROOT = Path("/tmp/eer-history-keyword-oracle-20261215")
STOPWORDS = set(
    "a an the and or but if then than as at by for from in into of on onto to with without is are was were be been being am do does did have has had it its this that these those i me my we our you your he him his she her they them their who whom what which where when why how not no yes so very just also can could may might must shall should will would up out over under all any each some such other same more most less few many much about between through during before after there here one two three four five six seven eight nine ten zero s t ll re ve d m don isn aren wasn weren".split()
)
SOURCES = {
    "v3": "az://orngwus2cresco/data/boren/outputs/v2611_eval/enus-display-v3-s1826-20261204/val_data_gen/0.jsonl",
    "A": "az://orngwus2cresco/data/boren/outputs/v2611_eval/eer-s3a-noctx-20261201/val_data_gen/0.jsonl",
}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def batch_score(items, name, pack):
    cache = ROOT / (name + ".compact.json")
    if cache.exists():
        existing = json.loads(cache.read_text())
        if not name.endswith("-segments") or any(item["RecoForMetrics"] for item in existing):
            return existing
    directory = ROOT / name
    directory.mkdir(exist_ok=True)
    with (directory / "input.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        for index, (reference, hypothesis) in enumerate(items):
            writer.writerow([str(index), measure._clean_hyp(hypothesis), measure._clean_ref(reference)])
    command = [
        str(measure._metric_bin(pack)),
        "-t",
        str(directory / "input.tsv"),
        "-o",
        str(directory),
        "--idcol",
        "0",
        "--recocol",
        "1",
        "--transcol",
        "2",
        "--nondisfluency",
        "-l",
        "en-us",
    ]
    if not (directory / "UtteranceResults.json").exists():
        with (directory / "stdout.log").open("w") as stream:
            subprocess.run(command, env=os.environ.copy(), check=True, stdout=stream, stderr=subprocess.STDOUT)
    records = json.loads((directory / "UtteranceResults.json").read_text())
    compact = [None] * len(items)
    for record in records:
        metric = record["Metrics"][0]
        if not metric["RecoForMetrics"] and metric.get("EmptyTxTokenAlignment"):
            metric["RecoForMetrics"] = " ".join(
                token["RecoToken"] for token in metric["EmptyTxTokenAlignment"] if token["RecoToken"]
            )
        compact[int(record["UtteranceId"])] = {
            key: metric.get(key)
            for key in (
                "TranscriptionForMetrics",
                "RecoForMetrics",
                "EntityInfo",
                "EntityAlignment",
                "TokenAlignment",
                "TagAt",
                "IndexesOfEntityTokens",
            )
        }
    assert all(record is not None for record in compact)
    dump(cache, compact)
    print("SCORED", name, len(compact), flush=True)
    return compact


def read_rows(label):
    path = ROOT / (label + ".jsonl")
    if not path.exists():
        bf.copy(SOURCES[label], str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [row for row in rows if row["asr_data_source"] in DATASETS]


def entity_spans(metric):
    spans = []
    aligned_to_reference = {}
    reference_index = 0
    for alignment_index, token in enumerate(metric["TokenAlignment"]):
        if token["TransToken"]:
            aligned_to_reference[alignment_index] = reference_index
            reference_index += 1
    indices = [
        aligned_to_reference[index] for index in metric["IndexesOfEntityTokens"] if index in aligned_to_reference
    ]
    cursor = 0
    reference = [token["TransToken"] for token in metric["TokenAlignment"] if token["TransToken"]]
    for alignment in metric["EntityAlignment"]:
        if not alignment["TransToken"]:
            continue
        selected = []
        text = ""
        while text != alignment["TransToken"]:
            assert cursor < len(indices), (text, alignment)
            selected.append(indices[cursor])
            cursor += 1
            text = " ".join(reference[index] for index in selected)
            assert alignment["TransToken"].startswith(text), (text, alignment)
        assert selected == list(range(selected[0], selected[-1] + 1)), (selected, text)
        spans.append((selected[0], selected[-1] + 1))
    assert cursor == len(indices)
    return spans


def mapping_for_record(row, metric, segment_metrics):
    detail = json.loads(row["asr_detail"])
    owners = []
    hypothesis = []
    for segment_index, segment_metric in enumerate(segment_metrics):
        tokens = segment_metric["RecoForMetrics"].split()
        hypothesis.extend(tokens)
        owners.extend([segment_index] * len(tokens))
    normalized_hypothesis = [word for token in metric["TokenAlignment"] for word in token["RecoToken"].split()]
    assert normalized_hypothesis == metric["RecoForMetrics"].split()
    reconciliation = {"deleted": 0, "inserted": 0, "replaced_source": 0, "replaced_target": 0}
    uncertain_hypothesis = set()
    if hypothesis != normalized_hypothesis:
        aligned_owners = []
        matcher = difflib.SequenceMatcher(None, hypothesis, normalized_hypothesis, autojunk=False)
        for operation, source_start, source_end, target_start, target_end in matcher.get_opcodes():
            if operation == "equal":
                aligned_owners.extend(owners[source_start:source_end])
            elif operation == "delete":
                reconciliation["deleted"] += source_end - source_start
            else:
                candidates = owners[source_start:source_end]
                if not candidates:
                    candidates = owners[max(0, source_start - 1) : min(len(owners), source_start + 1)]
                votes = Counter(candidates)
                owner = min(votes, key=lambda value: (-votes[value], value))
                aligned_owners.extend([owner] * (target_end - target_start))
                if len(votes) > 1:
                    uncertain_hypothesis.update(range(target_start, target_end))
                reconciliation["inserted" if operation == "insert" else "replaced_target"] += target_end - target_start
                if operation == "replace":
                    reconciliation["replaced_source"] += source_end - source_start
        owners = aligned_owners
        hypothesis = normalized_hypothesis
    assert len(owners) == len(hypothesis)
    reference = [token["TransToken"] for token in metric["TokenAlignment"] if token["TransToken"]]
    assert " ".join(reference).split() == metric["TranscriptionForMetrics"].split()
    ref_to_hyp = [[] for token in reference]
    ref_cursor = 0
    hyp_cursor = 0
    for token in metric["TokenAlignment"]:
        if token["TransToken"]:
            if token["RecoToken"]:
                ref_to_hyp[ref_cursor].extend(range(hyp_cursor, hyp_cursor + len(token["RecoToken"].split())))
            ref_cursor += 1
        if token["RecoToken"]:
            hyp_cursor += len(token["RecoToken"].split())
    left = [None] * len(reference)
    right = [None] * len(reference)
    previous = None
    for index, indices in enumerate(ref_to_hyp):
        left[index] = previous
        if indices:
            previous = indices[-1]
    following = None
    for index in reversed(range(len(reference))):
        right[index] = following
        if ref_to_hyp[index]:
            following = ref_to_hyp[index][0]
    spans = entity_spans(metric)
    alignments = [entity for entity in metric["EntityAlignment"] if entity["TransToken"]]
    assert len(spans) == len(alignments) == metric["EntityInfo"]["NumTransEnts"]
    original_entities = re.findall(r"<NE(?::[^>]+)?>\s*(.*?)\s*</NE(?::[^>]+)?>", row["gts"], flags=re.I | re.S)
    events = []
    for entity_index, ((start, end), alignment) in enumerate(zip(spans, alignments, strict=True)):
        entity = " ".join(reference[start:end])
        assert entity == alignment["TransToken"], (entity, alignment)
        indices = [hyp_index for ref_index in range(start, end) for hyp_index in ref_to_hyp[ref_index]]
        votes = Counter(owners[hyp_index] for hyp_index in indices)
        unmapped = not votes
        if not votes:
            neighbours = [hyp_index for hyp_index in (left[start], right[end - 1]) if hyp_index is not None]
            votes = Counter(owners[hyp_index] for hyp_index in neighbours)
        segment = min(votes, key=lambda value: (-votes[value], value)) if votes else None
        cross = len(set(owners[hyp_index] for hyp_index in indices)) > 1
        event = {
            "dataset": row["asr_data_source"],
            "recording": detail["extra_info"]["id"],
            "entity_index": entity_index,
            "reference": entity,
            "display_reference": re.sub(r"<[^>]+>", "", original_entities[entity_index]).strip()
            if len(original_entities) == len(alignments)
            else entity,
            "hypothesis": alignment["RecoToken"],
            "error": alignment["SubstitutionType"] != "COR",
            "segment": segment,
            "unmapped": unmapped,
            "cross_segment": cross,
            "normalization_ambiguous": bool(uncertain_hypothesis.intersection(indices)),
            "left_segment": min(votes) if votes else None,
            "right_segment": max(votes) if votes else None,
            "ref_token_start": start,
            "ref_token_end": end,
        }
        events.append(event)
    assert (
        sum(event["error"] for event in events)
        == metric["EntityInfo"]["NumTransEnts"] - metric["EntityInfo"]["NumTransEntsMatched"]
    )
    return events, reconciliation


def add_support(events, placement="segment", exclude_ambiguous=False):
    for event in events:
        current = event[placement]
        others = [other for other in events if other["entity_index"] != event["entity_index"]]
        eligible = not exclude_ambiguous or not (
            event["cross_segment"] or event["unmapped"] or event.get("normalization_ambiguous")
        )
        prior = [
            other
            for other in others
            if eligible
            and current is not None
            and other[placement] is not None
            and other[placement] < current
            and (
                not exclude_ambiguous
                or not (other["cross_segment"] or other["unmapped"] or other.get("normalization_ambiguous"))
            )
        ]
        same = [other for other in prior if other["reference"] == event["reference"]]
        words = set(event["reference"].split()) - STOPWORDS
        loose = [other for other in prior if words & (set(other["reference"].split()) - STOPWORDS)]
        event["prior_occurrences"] = len(same)
        event["prior_text_occurrences"] = sum(
            other["reference"] == event["reference"] and other["entity_index"] < event["entity_index"]
            for other in others
        )
        event["supports"] = {
            "H2-oracle": any(other[placement] >= current - 2 for other in same),
            "全部历史-oracle": bool(same),
            "全部历史-generated": any(not other["error"] for other in same),
            "整条录音": True,
            "整条录音-排除当前次": any(other["reference"] == event["reference"] for other in others),
            "整条录音-排除当前段": any(
                other["reference"] == event["reference"] and other[placement] != current for other in others
            ),
            "H2-oracle-宽松": any(other[placement] >= current - 2 for other in loose),
            "全部历史-oracle-宽松": bool(loose),
            "全部历史-generated-宽松": any(not other["error"] for other in loose),
            "整条录音-宽松": True,
        }


def summarize(events):
    summary = {}
    modes = list(events[0]["supports"])
    for dataset in DATASETS:
        selected = [event for event in events if event["dataset"] == dataset]
        total = len(selected)
        errors = sum(event["error"] for event in selected)
        modes_summary = {}
        for mode in modes:
            supported = [event for event in selected if event["supports"][mode]]
            fixed = sum(event["error"] for event in supported)
            modes_summary[mode] = {
                "supported": len(supported),
                "fixed": fixed,
                "support_pct": 100 * len(supported) / total,
                "before": 100 * errors / total,
                "after": 100 * (errors - fixed) / total,
                "gain_pct": 100 * fixed / errors,
                "pp": 100 * fixed / total,
            }
        buckets = {}
        for bucket, predicate in (
            ("0", lambda count: count == 0),
            ("1", lambda count: count == 1),
            ("2–4", lambda count: 2 <= count <= 4),
            ("≥5", lambda count: count >= 5),
        ):
            chosen = [event for event in selected if predicate(event["prior_occurrences"])]
            buckets[bucket] = {"entities": len(chosen), "errors": sum(event["error"] for event in chosen)}
        entities = defaultdict(list)
        for event in selected:
            entities[event["reference"]].append(event)
        top = []
        for entity, occurrences in entities.items():
            beneficial = [event for event in occurrences if event["error"] and event["supports"]["全部历史-oracle"]]
            if beneficial:
                top.append(
                    {
                        "reference": entity,
                        "display_reference": occurrences[0]["display_reference"],
                        "occurrences": len(occurrences),
                        "errors": sum(event["error"] for event in occurrences),
                        "beneficial_errors": len(beneficial),
                        "wrong_forms": dict(Counter(event["hypothesis"] or "∅" for event in beneficial)),
                    }
                )
        top.sort(key=lambda item: (-item["errors"], -item["beneficial_errors"], item["reference"]))
        inconsistent = [event for event in selected if event["error"] and event["supports"]["全部历史-generated"]]
        text_buckets = {}
        for bucket, predicate in (
            ("0", lambda count: count == 0),
            ("1", lambda count: count == 1),
            ("2–4", lambda count: 2 <= count <= 4),
            ("≥5", lambda count: count >= 5),
        ):
            chosen = [event for event in selected if predicate(event["prior_text_occurrences"])]
            text_buckets[bucket] = {"entities": len(chosen), "errors": sum(event["error"] for event in chosen)}
        summary[dataset] = {
            "entities": total,
            "errors": errors,
            "recordings": len(set(event["recording"] for event in selected)),
            "modes": modes_summary,
            "buckets": buckets,
            "text_buckets": text_buckets,
            "top_entities": top[:15],
            "inconsistent_errors": len(inconsistent),
            "inconsistent_recording_entity_pairs": len(
                set((event["recording"], event["reference"]) for event in inconsistent)
            ),
            "inconsistent_recordings": len(set(event["recording"] for event in inconsistent)),
            "unmapped": sum(event["unmapped"] for event in selected),
            "cross_segment": sum(event["cross_segment"] for event in selected),
            "ambiguous_errors": sum(
                event["error"] and (event["cross_segment"] or event["unmapped"]) for event in selected
            ),
        }
    aggregate = {}
    total = sum(item["entities"] for item in summary.values())
    errors = sum(item["errors"] for item in summary.values())
    for mode in modes:
        before = sum(item["modes"][mode]["before"] for item in summary.values()) / 5
        after = sum(item["modes"][mode]["after"] for item in summary.values()) / 5
        fixed = sum(item["modes"][mode]["fixed"] for item in summary.values())
        aggregate[mode] = {
            "macro": {"before": before, "after": after, "gain_pct": 100 * (1 - after / before), "pp": before - after},
            "micro": {
                "before": 100 * errors / total,
                "after": 100 * (errors - fixed) / total,
                "gain_pct": 100 * fixed / errors,
                "pp": 100 * fixed / total,
            },
            "supported": sum(item["modes"][mode]["supported"] for item in summary.values()),
            "fixed": fixed,
        }
    return {"datasets": summary, "aggregate": aggregate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("score", "analyze", "all"), default="all")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    pack = measure.ensure_pack_dir(ROOT / "pack")
    reference_rows = read_rows("v3")
    canonical_metrics = batch_score(
        [(row["gts"], re.sub(r"<[^>]+>", " ", measure._clean_ref(row["gts"]))) for row in reference_rows],
        "reference-self",
        pack,
    )
    canonical_entities = {}
    for row, metric in zip(reference_rows, canonical_metrics, strict=True):
        alignments = [entity for entity in metric["EntityAlignment"] if entity["TransToken"]]
        assert len(alignments) == row["eer_n_ref"]
        canonical_entities[json.loads(row["asr_detail"])["extra_info"]["id"]] = [
            entity["TransToken"] for entity in alignments
        ]
    result = {}
    for label in SOURCES:
        rows = read_rows(label)
        assert len(rows) == 125
        parents = batch_score(
            [(row["gts"], get_hyp_text(json.loads(row["asr_detail"])["segment_outputs"])) for row in rows],
            label + "-parents",
            pack,
        )
        outputs = [output for row in rows for output in json.loads(row["asr_detail"])["segment_outputs"]]
        assert len(outputs) == 3889
        segments = batch_score([("", get_hyp_text(output)) for output in outputs], label + "-segments", pack)
        if args.stage == "score":
            continue
        events = []
        cursor = 0
        reproduction = defaultdict(
            lambda: {
                "saved_errors": 0,
                "official_errors": 0,
                "saved_entities": 0,
                "official_entities": 0,
                "segments": 0,
            }
        )
        normalization = defaultdict(Counter)
        reference_variants = []
        for row, metric in zip(rows, parents, strict=True):
            count = len(json.loads(row["asr_detail"])["segment_outputs"])
            counts = reproduction[row["asr_data_source"]]
            counts["saved_errors"] += row["eer_n_err"]
            counts["official_errors"] += (
                metric["EntityInfo"]["NumTransEnts"] - metric["EntityInfo"]["NumTransEntsMatched"]
            )
            counts["saved_entities"] += row["eer_n_ref"]
            counts["official_entities"] += metric["EntityInfo"]["NumTransEnts"]
            counts["segments"] += count
            record_events, reconciliation = mapping_for_record(row, metric, segments[cursor : cursor + count])
            canonical = canonical_entities[json.loads(row["asr_detail"])["extra_info"]["id"]]
            for event, reference in zip(record_events, canonical, strict=True):
                event["scored_reference"] = event["reference"]
                if event["reference"] != reference:
                    reference_variants.append(
                        {
                            "recording": event["recording"],
                            "entity_index": event["entity_index"],
                            "scored_reference": event["reference"],
                            "canonical_reference": reference,
                        }
                    )
                event["reference"] = reference
                if event["display_reference"] == event["scored_reference"]:
                    event["display_reference"] = reference
            normalization[row["asr_data_source"]].update(reconciliation)
            normalization[row["asr_data_source"]]["affected_recordings"] += any(reconciliation.values())
            normalization[row["asr_data_source"]]["ambiguous_entities"] += sum(
                event["normalization_ambiguous"] for event in record_events
            )
            add_support(record_events)
            events.extend(record_events)
            cursor += count
        result[label] = summarize(events)
        result[label]["reproduction"] = dict(reproduction)
        result[label]["normalization_reconciliation"] = dict(normalization)
        result[label]["reference_normalization_variants"] = reference_variants
        dump(ROOT / (label + "-events.json"), events)
        sensitivity = {}
        for placement in ("left_segment", "right_segment", "exclude_ambiguous"):
            grouped = defaultdict(list)
            for event in events:
                grouped[event["recording"]].append(dict(event))
            alternative = []
            for record_events in grouped.values():
                add_support(
                    record_events,
                    "segment" if placement == "exclude_ambiguous" else placement,
                    placement == "exclude_ambiguous",
                )
                alternative.extend(record_events)
            sensitivity[placement] = summarize(alternative)
        result[label]["segmentation_sensitivity"] = sensitivity
        print("ANALYZED", label, json.dumps(result[label]["aggregate"], ensure_ascii=False), flush=True)
    if result:
        result["sources"] = SOURCES
        result["stopwords"] = sorted(STOPWORDS)
        dump(ROOT / "results.json", result)


if __name__ == "__main__":
    main()
