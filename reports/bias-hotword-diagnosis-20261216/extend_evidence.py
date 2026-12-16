"""补充完整短语覆盖、人工类型标签和新发生删除的可核对证据。"""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict

from diagnose import DATASETS, ROOT, bucket, contained, entries, identity, transitions


def load_gzip(name):
    with gzip.open(ROOT / name, "rt") as stream:
        return json.load(stream)


def reference_annotations(text):
    return re.findall(r"<(NE(?::[^>]+)?|PName)>\s*(.*?)\s*</(?:NE(?::[^>]+)?|PName)>", text, flags=re.I | re.S)


def match_summary(events, field):
    result = {}
    for selected, label in ((True, "covered"), (False, "uncovered")):
        subset = [event for event in events if event[field] == selected]
        result[label] = transitions(subset)
    counts = Counter()
    for event in events:
        covered = event[field]
        if event["A_error"] and not event["B_error"]:
            counts["有词修复" if covered else "无词修复"] += 1
        elif not event["A_error"] and event["B_error"]:
            counts[
                "抄错词候选"
                if event["lure"]
                else "有正确词仍新增错"
                if covered
                else "无词且A_H2支持的新增错候选"
                if event["history_h2"]
                else "其他无词新增错"
            ] += 1
    result["transitions"] = counts
    result["failed"] = Counter(
        event["failure_kind"] for event in events if event[field] and event["A_error"] and event["B_error"]
    )
    result["covered_unique_recording_entities"] = len(
        {(event["recording"], event["reference"]) for event in events if event[field] and event["A_error"]}
    )
    result["covered_recordings"] = len({event["recording"] for event in events if event[field] and event["A_error"]})
    return result


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    mapping = json.loads((ROOT / "normalization.json").read_text())
    type_path = ROOT / "entity-types.json"
    types = json.loads(type_path.read_text()) if type_path.exists() else {}
    reference_rows = [json.loads(line) for line in (ROOT / "A.jsonl").open()]
    reference_rows = {identity(row): row for row in reference_rows if row["asr_data_source"] in DATASETS}
    annotations = {}
    for key, row in reference_rows.items():
        annotations[key] = reference_annotations(row["gts"])
    review, raw_examples = {}, {}
    for label in ("B1", "B2", "B3"):
        events = load_gzip(f"{label}-events.json.gz")
        rows = [json.loads(line) for line in (ROOT / f"{label}.jsonl").open()]
        rows = {identity(row): json.loads(row["asr_detail"]) for row in rows if row["asr_data_source"] in DATASETS}
        normalized_segments = json.loads((ROOT / f"{label}-segments.compact.json").read_text())
        history_by_recording = {}
        cursor = 0
        for key, detail in rows.items():
            count = len(detail["segment_outputs"])
            history_by_recording[key] = [
                segment["RecoForMetrics"].split() for segment in normalized_segments[cursor : cursor + count]
            ]
            cursor += count
        assert cursor == len(normalized_segments)
        reference_details = {key: json.loads(row["asr_detail"]) for key, row in reference_rows.items()}
        normalized_groups, raw_groups = {}, {}
        entity_counts = Counter(event["recording"] for event in events)
        entity_trajectories = defaultdict(list)
        for event in events:
            entity_trajectories[event["recording"], event["reference"]].append(event)
        for key, detail in rows.items():
            raw_groups[key] = [entries(prompt) for prompt in detail["previous_contexts"]]
            normalized_groups[key] = [
                [[mapping[form] for form in group] for group in groups] for groups in raw_groups[key]
            ]
        for event in events:
            key = event["dataset"], event["recording"]
            entity_annotations = annotations[key]
            if len(entity_annotations) == entity_counts[event["recording"]]:
                tag, display = entity_annotations[event["entity_index"]]
                event["display_reference"] = re.sub(r"<[^>]+>", "", display).strip()
            else:
                tag = "无法一一映射"
            selected = normalized_groups[key][event["segment"]]
            phrase_match = [
                index
                for index, group in enumerate(selected)
                if any(contained(event["reference"], form.split()) for form in group)
            ]
            event["phrase_strict"] = bool(phrase_match)
            event["phrase_position"] = phrase_match[0] + 1 if phrase_match else None
            event["phrase_prompt_spelling"] = (
                " / ".join(raw_groups[key][event["segment"]][phrase_match[0]]) if phrase_match else ""
            )
            alias_counts = []
            patterns = [form.split() for form in selected[phrase_match[0]] if form] if phrase_match else []
            for history in history_by_recording[key][: event["segment"]]:
                starts = {
                    index
                    for pattern in patterns
                    for index in range(len(history) - len(pattern) + 1)
                    if history[index : index + len(pattern)] == pattern
                }
                alias_counts.append(len(starts))
            event["prior_count_alias"] = sum(alias_counts)
            event["age_segments_alias"] = next(
                (len(alias_counts) - index for index in reversed(range(len(alias_counts))) if alias_counts[index]), None
            )
            phrase = re.escape(event["display_reference"])
            event["literal_phrase"] = (
                any(
                    re.search(r"(?<!\w)" + phrase + r"(?!\w)", form, re.I)
                    for group in raw_groups[key][event["segment"]]
                    for form in group
                )
                if phrase
                else False
            )
            event["literal_strict"] = any(
                event["display_reference"] == form for group in raw_groups[key][event["segment"]] for form in group
            )
            event["casefold_literal"] = any(
                event["display_reference"].casefold() == form.casefold()
                for group in raw_groups[key][event["segment"]]
                for form in group
            )
            event["raw_canonical_entry"] = any(
                event["reference"].casefold() == form.casefold()
                for group in raw_groups[key][event["segment"]]
                for form in group
            )
            event["original_tag"] = tag
            event["entity_type"] = types.get(event["reference"], "待人工分类")
            same_history = [
                other
                for other in entity_trajectories[event["recording"], event["reference"]]
                if other["segment"] < event["segment"]
            ]
            event["lure_prior_same_entity_wrong"] = (
                sum(other["B_error"] and other["B_hypothesis"] == event["B_hypothesis"] for other in same_history)
                if event["lure"]
                else 0
            )
            compact_reference = re.sub(r"[^a-z0-9]", "", event["reference"])
            compact_hypothesis = re.sub(r"[^a-z0-9]", "", event["B_hypothesis"])
            event["lure_morphology_only"] = (
                event["lure"]
                and bool(compact_hypothesis)
                and (compact_reference == compact_hypothesis + "s" or compact_hypothesis == compact_reference + "s")
            )
            event["reference_phrase_in_A_alignment"] = bool(
                contained(event["reference"], event["A_hypothesis"].split())
            )
            event["reference_phrase_in_B_alignment"] = bool(
                contained(event["reference"], event["B_hypothesis"].split())
            )
            event["B_spacing_only"] = (
                bool(compact_reference)
                and compact_reference == compact_hypothesis
                and not event["reference_phrase_in_B_alignment"]
            )
            if event["A_error"] and event["phrase_strict"]:
                review.setdefault(
                    event["reference"],
                    dict(
                        reference=event["reference"],
                        display=event["display_reference"],
                        datasets=set(),
                        tags=set(),
                        occurrences=Counter(),
                    ),
                )
                review[event["reference"]]["datasets"].add(event["dataset"])
                review[event["reference"]]["tags"].add(tag)
                review[event["reference"]]["occurrences"][label] += 1
                raw_examples[label, event["recording"], event["entity_index"]] = dict(
                    event,
                    A_raw_segment=reference_details[key]["segment_outputs"][event["segment"]],
                    B_raw_segment=rows[key]["segment_outputs"][event["segment"]],
                    actual_prompt=rows[key]["previous_contexts"][event["segment"]],
                )
        extended = {
            field: match_summary(events, field)
            for field in (
                "strict",
                "phrase_strict",
                "literal_strict",
                "casefold_literal",
                "literal_phrase",
                "raw_canonical_entry",
                "loose",
            )
        }
        group_tables = {}
        for covered_field in ("strict", "phrase_strict"):
            bins = {}
            for field in (
                "prompt_terms",
                "position",
                "age_segments",
                "prior_count",
                "age_segments_alias",
                "prior_count_alias",
                "dataset",
                "entity_type",
            ):
                grouped = defaultdict(list)
                for event in events:
                    if not event[covered_field] or not event["A_error"]:
                        continue
                    value = (
                        event["phrase_position"]
                        if field == "position" and covered_field == "phrase_strict"
                        else event[field]
                    )
                    selected = (
                        value
                        if field in {"dataset", "entity_type"}
                        else bucket(
                            value,
                            {
                                "prompt_terms": [20, 50, 100, 200, 400, 1000],
                                "position": [10, 25, 50, 100, 200, 1000],
                                "age_segments": [1, 2, 5, 10, 50],
                                "prior_count": [0, 1, 2, 4, 10],
                                "age_segments_alias": [1, 2, 5, 10, 50],
                                "prior_count_alias": [0, 1, 2, 4, 10],
                            }[field],
                        )
                    )
                    grouped[selected].append(event)
                bins[field] = {
                    key: dict(
                        transitions(values),
                        recordings=len({event["recording"] for event in values}),
                        unique_entities=len({event["reference"] for event in values}),
                    )
                    for key, values in grouped.items()
                }
            group_tables[covered_field] = bins
        deletion = load_gzip(f"{label}-deletions.json.gz")
        keys = {
            name: Counter(
                (event["recording"], event["reference_index"], event["token"])
                for event in deletion
                if event["label"] == name
            )
            for name in ("A", label)
        }
        introduced, recovered = keys[label] - keys["A"], keys["A"] - keys[label]
        deleted_new, deleted_recovered = [], []
        for name, changes, destination in ((label, introduced, deleted_new), ("A", recovered, deleted_recovered)):
            remaining = changes.copy()
            for event in deletion:
                key = event["recording"], event["reference_index"], event["token"]
                if event["label"] == name and remaining[key]:
                    destination.append(event)
                    remaining[key] -= 1
        deletion_transitions = dict(
            new=len(deleted_new),
            recovered=len(deleted_recovered),
            A_total=sum(keys["A"].values()),
            B_total=sum(keys[label].values()),
            unmapped=sum(event["reference_index"] is None for event in deletion),
        )
        assert deletion_transitions["B_total"] - deletion_transitions["A_total"] == len(deleted_new) - len(
            deleted_recovered
        )
        breakdowns = {}
        for field in ("dataset", "entity", "boundary", "prompt_terms"):
            grouped = defaultdict(Counter)
            for name, subset in (("new", deleted_new), ("recovered", deleted_recovered)):
                for event in subset:
                    value = (
                        bucket(event[field], [20, 50, 100, 200, 400, 1000])
                        if field == "prompt_terms"
                        else str(event[field])
                    )
                    grouped[value][name] += 1
            breakdowns[field] = grouped
        segment_counts = Counter(
            bucket(segment["terms"], [20, 50, 100, 200, 400, 1000])
            for segment in load_gzip(f"{label}-segments.json.gz")
        )
        extended["bins"] = group_tables
        extended["deletion_transitions"] = deletion_transitions
        extended["new_deletion_breakdowns"] = breakdowns
        extended["segment_counts_by_length"] = segment_counts
        extended["dataset_rates"] = summary[label]["per_dataset"]
        extended["coverage_additions"] = dict(
            phrase_beyond_entry=sum(
                event["A_error"] and event["phrase_strict"] and not event["strict"] for event in events
            ),
            phrase_fixes_beyond_entry=sum(
                event["A_error"] and not event["B_error"] and event["phrase_strict"] and not event["strict"]
                for event in events
            ),
        )
        covered_errors = [event for event in events if event["A_error"] and event["phrase_strict"]]
        extended["scoring_caveats"] = dict(
            baseline_already_contains_reference=sum(
                event["reference_phrase_in_A_alignment"] for event in covered_errors
            ),
            still_wrong_but_contains_correct_phrase=sum(
                event["B_error"] and event["reference_phrase_in_B_alignment"] for event in covered_errors
            ),
            still_wrong_spacing_only=sum(event["B_error"] and event["B_spacing_only"] for event in covered_errors),
            fixed_but_A_already_contained_phrase=sum(
                not event["B_error"] and event["reference_phrase_in_A_alignment"] for event in covered_errors
            ),
        )
        if types:
            assert all(event["entity_type"] != "待人工分类" for event in covered_errors)
        extended["covered_error_entity_frequency"] = Counter(
            event["reference"] for event in events if event["A_error"] and event["phrase_strict"]
        )
        extended["historical_opportunities"] = dict(
            prior_oracle=sum(event["A_error"] and event["prior_oracle"] for event in events),
            prior_oracle_loose=sum(event["A_error"] and event["prior_oracle_loose"] for event in events),
            prior_generated=sum(event["A_error"] and event["prior_generated"] for event in events),
            strict_in_prior_generated=sum(
                event["A_error"] and event["strict"] and event["prior_generated"] for event in events
            ),
            loose_in_prior_oracle=sum(
                event["A_error"] and event["loose"] and event["prior_oracle_loose"] for event in events
            ),
        )
        extended["history_h2_uncovered"] = transitions(
            [event for event in events if event["history_h2"] and not event["phrase_strict"]]
        )
        extended["no_prompt_first_segment"] = transitions([event for event in events if event["segment"] == 0])
        first_segment_examples = []
        for key, detail in rows.items():
            assert detail["prompt"] == reference_details[key]["prompt"]
            assert not detail["previous_contexts"][0] and not reference_details[key]["previous_contexts"][0]
            if detail["segment_outputs"][0] != reference_details[key]["segment_outputs"][0]:
                first_segment_examples.append(
                    dict(
                        dataset=key[0],
                        recording=key[1],
                        A=reference_details[key]["segment_outputs"][0],
                        B=detail["segment_outputs"][0],
                    )
                )
        extended["first_segment_output_differences"] = len(first_segment_examples)
        (ROOT / f"{label}-first-segment-differences.json").write_text(
            json.dumps(first_segment_examples, ensure_ascii=False, indent=2) + "\n"
        )
        extended["new_error_categories"] = dict(
            correct_in_prompt=sum(
                not event["A_error"] and event["B_error"] and event["phrase_strict"] for event in events
            ),
            correct_absent=sum(
                not event["A_error"] and event["B_error"] and not event["phrase_strict"] for event in events
            ),
            lure=sum(not event["A_error"] and event["B_error"] and event["lure"] for event in events),
            lure_and_correct_present=sum(
                not event["A_error"] and event["B_error"] and event["lure"] and event["phrase_strict"]
                for event in events
            ),
            lure_repeats_same_entity_previous_error=sum(
                not event["A_error"]
                and event["B_error"]
                and event["lure"]
                and event["lure_prior_same_entity_wrong"] > 0
                for event in events
            ),
            lure_morphology_only=sum(
                not event["A_error"] and event["B_error"] and event["lure_morphology_only"] for event in events
            ),
        )
        summary[label]["extended"] = extended
        for field in ("literal_strict", "casefold_literal"):
            summary[label][field] = dict(
                extended[field], baseline_error_coverage=extended[field]["covered"]["A_errors"]
            )
        examples = [
            event
            for event in events
            if event["A_error"]
            and event["phrase_strict"]
            or event["transition"] in {"抄错词候选", "有正确词仍新增错", "无词且A_H2支持的新增错候选"}
        ]
        (ROOT / f"{label}-examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")
        with gzip.open(ROOT / f"{label}-events.json.gz", "wt") as stream:
            json.dump(events, stream, ensure_ascii=False)
        with gzip.open(ROOT / f"{label}-new-deletions.json.gz", "wt") as stream:
            json.dump(dict(new=deleted_new, recovered=deleted_recovered), stream, ensure_ascii=False)
    with (ROOT / "type-review.csv").open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["reference", "display", "datasets", "tags", "occurrences"], lineterminator="\n"
        )
        writer.writeheader()
        for key in sorted(review):
            event = review[key]
            writer.writerow(
                dict(
                    event,
                    datasets=" / ".join(sorted(event["datasets"])),
                    tags=" / ".join(sorted(event["tags"])),
                    occurrences=dict(event["occurrences"]),
                )
            )
    with gzip.open(ROOT / "raw-examples.json.gz", "wt") as stream:
        json.dump(list(raw_examples.values()), stream, ensure_ascii=False)
    (ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (ROOT / "input-hashes.json").write_text(
        json.dumps(
            {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in ROOT.glob("*.jsonl")}, indent=2
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                label: {
                    field: summary[label]["extended"][field]
                    for field in ("strict", "phrase_strict", "new_error_categories", "deletion_transitions")
                }
                for label in summary
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
