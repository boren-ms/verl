"""远程 CPU：冻结评分、实际 prompt 覆盖、实体转移、删除与历史轨迹审计。"""

import difflib
import gzip
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf
import reused_alignment as alignment

from recipe.phimm.agentic.hotword_rules import RuleSelector
from recipe.phimm.reward import asr_inhouse_measure as measure
from recipe.phimm.reward.asr_response import get_hyp_text

ROOT = Path(os.environ.get("DIAG_ROOT", "/tmp/bias-hotword-diagnosis-20261216"))
BASE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/"
ARCHIVE = BASE + "bias-hotword-decode-20261215/analysis/"
DATASETS = alignment.DATASETS


def dump(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def get_file(uri, path):
    if not path.exists():
        bf.copy(uri, str(path))
    return path


def identity(row):
    return row["asr_data_source"], str(json.loads(row["asr_detail"])["extra_info"]["id"])


def entries(prompt):
    groups = re.findall(r"\*[^*]+\*(?: / \*[^*]+\*)*", prompt)
    assert not prompt or groups, prompt[:200]
    return [re.findall(r"\*([^*]+)\*", group) for group in groups]


def contained(phrase, tokens):
    words = phrase.split()
    return sum(tokens[index : index + len(words)] == words for index in range(len(tokens) - len(words) + 1))


def bucket(number, bounds):
    if number is None:
        return "未知"
    lower = 0
    for upper in bounds:
        if number <= upper:
            return f"{lower}–{upper}"
        lower = upper + 1
    return f">{bounds[-1]}"


def transitions(events):
    counts = Counter()
    for event in events:
        counts["entities"] += 1
        counts["A_errors"] += event["A_error"]
        counts["B_errors"] += event["B_error"]
        counts["fixed"] += event["A_error"] and not event["B_error"]
        counts["new"] += not event["A_error"] and event["B_error"]
    return dict(counts)


def prepare():
    ROOT.mkdir(exist_ok=True)
    alignment.ROOT = ROOT
    pack = measure.ensure_pack_dir(Path("/tmp/eer-history-keyword-oracle-20261215/pack"))
    digest = hashlib.sha256(measure._metric_bin(pack).read_bytes()).hexdigest()
    assert digest == "329cce87466c14b8d97a5bc05d665ebb36080601ac6057617b65aa260d3ad920"
    rows_by_label, metrics_by_label, segments_by_label = {}, {}, {}
    for label in ("A", "B1", "B2", "B3"):
        name = "enus-display-v3-s1826-20261204" if label == "A" else f"bias-hotword-{label.lower()}-v3-20261215"
        source = get_file(BASE + name + "/val_data_gen/0.jsonl", ROOT / f"{label}.jsonl")
        rows = [json.loads(line) for line in source.open()]
        rows = [row for row in rows if row["asr_data_source"] in DATASETS]
        assert len(rows) == 125
        rows_by_label[label] = rows
        official = get_file(ARCHIVE + f"official-{label}.json.gz", ROOT / f"official-{label}.json.gz")
        metrics = [None] * len(rows)
        for item in json.loads(gzip.decompress(official.read_bytes())):
            metric = item["Metrics"][0]
            metrics[int(item["UtteranceId"])] = metric
        for row, metric in zip(rows, metrics, strict=True):
            assert row["eer_n_ref"] == metric["EntityInfo"]["NumTransEnts"]
            assert row["eer_n_err"] == sum(
                entity["SubstitutionType"] != "COR" for entity in metric["EntityAlignment"] if entity["TransToken"]
            )
        metrics_by_label[label] = metrics
        outputs = [output for row in rows for output in json.loads(row["asr_detail"])["segment_outputs"]]
        assert len(outputs) == 3889
        cache = ROOT / f"{label}-segments.compact.json"
        if label == "A" and not cache.exists():
            shutil.copyfile("/tmp/eer-history-keyword-oracle-20261215/v3-segments.compact.json", cache)
        segments_by_label[label] = alignment.batch_score(
            [("", get_hyp_text(output)) for output in outputs], label + "-segments", pack
        )
        print("准备", label, flush=True)
    canonical = alignment.batch_score(
        [(row["gts"], re.sub(r"<[^>]+>", " ", measure._clean_ref(row["gts"]))) for row in rows_by_label["A"]],
        "canonical-self",
        pack,
    )
    reference_order = [identity(row) for row in rows_by_label["A"]]
    for label in ("B1", "B2", "B3"):
        cursor = 0
        records = {}
        for row, metric in zip(rows_by_label[label], metrics_by_label[label], strict=True):
            count = len(json.loads(row["asr_detail"])["segment_outputs"])
            records[identity(row)] = row, metric, segments_by_label[label][cursor : cursor + count]
            cursor += count
        assert set(records) == set(reference_order)
        rows_by_label[label] = [records[key][0] for key in reference_order]
        metrics_by_label[label] = [records[key][1] for key in reference_order]
        segments_by_label[label] = [segment for key in reference_order for segment in records[key][2]]
    replay = {}
    all_forms = set()
    for label, rows in rows_by_label.items():
        replay[label] = {}
        for row in rows:
            detail = json.loads(row["asr_detail"])
            for prompt in detail["previous_contexts"]:
                all_forms.update(form for group in entries(prompt) for form in group) if label != "A" else None
    for row in rows_by_label["A"]:
        detail = json.loads(row["asr_detail"])
        selector = RuleSelector("r4", 1000)
        prompts = []
        for output in detail["segment_outputs"]:
            terms = [list(entry.forms) for entry in selector.entries()[:1000]]
            prompts.append(terms)
            all_forms.update(form for group in terms for form in group)
            selector.observe(get_hyp_text(output))
        replay["A"][identity(row)] = prompts
    forms = sorted(all_forms)
    normalized = alignment.batch_score([("", term) for term in forms], "terms", pack)
    mapping = {term: metric["RecoForMetrics"].strip() for term, metric in zip(forms, normalized, strict=True)}
    dump("normalization.json", mapping)
    return rows_by_label, metrics_by_label, segments_by_label, canonical, replay, mapping, digest


def reference_owners(metric, segments):
    joined = [token for item in segments for token in item["RecoForMetrics"].split()]
    owners = [index for index, item in enumerate(segments) for token in item["RecoForMetrics"].split()]
    target = metric["RecoForMetrics"].split()
    if joined != target:
        new_owners = []
        for operation, source_start, source_end, target_start, target_end in difflib.SequenceMatcher(
            None, joined, target, autojunk=False
        ).get_opcodes():
            if operation == "equal":
                new_owners.extend(owners[source_start:source_end])
            elif operation != "delete":
                votes = Counter(owners[source_start:source_end] or owners[max(0, source_start - 1) : source_start + 1])
                owner = min(votes, key=lambda value: (-votes[value], value))
                new_owners.extend([owner] * (target_end - target_start))
        owners = new_owners
    result, hypothesis_index = [], 0
    for token in metric["TokenAlignment"]:
        count = len(token["RecoToken"].split())
        if token["TransToken"]:
            votes = Counter(owners[hypothesis_index : hypothesis_index + count])
            result.append(min(votes, key=lambda value: (-votes[value], value)) if votes else None)
        hypothesis_index += count
    left = None
    for index, owner in enumerate(result):
        if owner is not None:
            left = owner
        elif left is not None:
            result[index] = left
    right = None
    for index in reversed(range(len(result))):
        if result[index] is None:
            result[index] = right
        else:
            right = result[index]
    return result


def main():
    rows_by_label, metrics_by_label, segments_by_label, canonical, replay, mapping, digest = prepare()
    details = {label: [json.loads(row["asr_detail"]) for row in rows] for label, rows in rows_by_label.items()}
    all_events, segment_slices = {}, {}
    normalization = defaultdict(Counter)
    for label, rows in rows_by_label.items():
        cursor = 0
        all_events[label], segment_slices[label] = [], []
        for row_index, (row, metric) in enumerate(zip(rows, metrics_by_label[label], strict=True)):
            count = len(details[label][row_index]["segment_outputs"])
            segments = segments_by_label[label][cursor : cursor + count]
            segment_slices[label].append(segments)
            events, reconciled = alignment.mapping_for_record(row, metric, segments)
            normalization[label].update(reconciled)
            canonical_entities = [
                entry["TransToken"] for entry in canonical[row_index]["EntityAlignment"] if entry["TransToken"]
            ]
            assert len(events) == len(canonical_entities)
            for event, reference in zip(events, canonical_entities, strict=True):
                event["scored_reference"] = event["reference"]
                event["reference"] = reference
            all_events[label].append(events)
            cursor += count
    original_events = json.loads(Path("/tmp/eer-history-keyword-oracle-20261215/v3-events.json").read_text())
    support = {(str(event["recording"]), event["entity_index"]): event for event in original_events}
    outputs = {}
    for label in ("B1", "B2", "B3"):
        events, segments_audit, deletion_audit = [], [], []
        for row_index, row in enumerate(rows_by_label["A"]):
            assert identity(row) == identity(rows_by_label[label][row_index])
            baseline = details["A"][row_index]
            biased = details[label][row_index]
            baseline_segments = segment_slices["A"][row_index]
            biased_segments = segment_slices[label][row_index]
            assert baseline["asr_segments"] == biased["asr_segments"]
            groups_by_segment = [entries(prompt) for prompt in biased["previous_contexts"]]
            normalized_groups = [
                [[mapping[form] for form in group] for group in groups] for groups in groups_by_segment
            ]
            baseline_normalized = [segment["RecoForMetrics"].split() for segment in baseline_segments]
            biased_normalized = [segment["RecoForMetrics"].split() for segment in biased_segments]
            for segment_index, groups in enumerate(groups_by_segment):
                segments_audit.append(
                    dict(
                        dataset=row["asr_data_source"],
                        recording=identity(row)[1],
                        segment=segment_index,
                        terms=len(groups),
                        prompt_chars=len(biased["previous_contexts"][segment_index]),
                    )
                )
            for event_a, event_b in zip(all_events["A"][row_index], all_events[label][row_index], strict=True):
                assert event_a["reference"] == event_b["reference"]
                segment = event_a["segment"]
                assert segment is not None
                reference = event_a["reference"]
                groups = groups_by_segment[segment]
                normalized = normalized_groups[segment]
                flat = {form for group in normalized for form in group if form}
                matched = [index for index, group in enumerate(normalized) if reference in group]
                reference_words = set(reference.split()) - alignment.STOPWORDS
                loose = bool(reference_words & {word for form in flat for word in form.split()})
                prior = [
                    index for index, tokens in enumerate(biased_normalized[:segment]) if contained(reference, tokens)
                ]
                original_prior = [
                    index for index, tokens in enumerate(baseline_normalized[:segment]) if contained(reference, tokens)
                ]
                history_count = sum(contained(reference, tokens) for tokens in biased_normalized[:segment])
                history_h2 = any(
                    contained(reference, tokens) for tokens in baseline_normalized[max(0, segment - 2) : segment]
                )
                hypothesis_b = event_b["hypothesis"]
                lure = bool(
                    hypothesis_b
                    and hypothesis_b in flat
                    and hypothesis_b != reference
                    and hypothesis_b != event_a["hypothesis"]
                )
                saved = support[str(event_a["recording"]), event_a["entity_index"]]
                prompt_a_forms = {mapping[form] for group in replay["A"][identity(row)][segment] for form in group}
                event = dict(
                    dataset=event_a["dataset"],
                    recording=str(event_a["recording"]),
                    entity_index=event_a["entity_index"],
                    reference=reference,
                    display_reference=event_a["display_reference"],
                    A_hypothesis=event_a["hypothesis"],
                    B_hypothesis=hypothesis_b,
                    A_error=event_a["error"],
                    B_error=event_b["error"],
                    segment=segment,
                    B_segment=event_b["segment"],
                    segment_disagrees=segment != event_b["segment"],
                    placement_uncertain=event_a["unmapped"]
                    or event_a["cross_segment"]
                    or event_a["normalization_ambiguous"],
                    strict=bool(matched),
                    loose=loose,
                    literal_strict=any(event_a["display_reference"] == form for group in groups for form in group),
                    casefold_literal=any(
                        event_a["display_reference"].casefold() == form.casefold() for group in groups for form in group
                    ),
                    prompt_terms=len(groups),
                    position=matched[0] + 1 if matched else None,
                    prompt_spelling=" / ".join(groups[matched[0]]) if matched else "",
                    prior_count=history_count,
                    age_segments=segment - max(prior) if prior else None,
                    history_age_a=segment - max(original_prior) if original_prior else None,
                    history_h2=history_h2,
                    lure=lure,
                    lure_spelling=next(
                        (form for group in groups for form in group if mapping[form] == hypothesis_b), ""
                    ),
                    replay_a_strict=reference in prompt_a_forms,
                    prior_oracle=saved["supports"]["全部历史-oracle"],
                    prior_oracle_loose=saved["supports"]["全部历史-oracle-宽松"],
                    prior_generated=saved["supports"]["全部历史-generated"],
                    ref_start=event_a["ref_token_start"],
                    ref_end=event_a["ref_token_end"],
                )
                alternate_segment = event_b["segment"]
                event["strict_b_placement"] = alternate_segment is not None and reference in {
                    form for group in normalized_groups[alternate_segment] for form in group
                }
                if event["A_error"] and not event["B_error"]:
                    event["transition"] = "有词修复" if matched else "无词修复"
                elif not event["A_error"] and event["B_error"]:
                    event["transition"] = (
                        "抄错词候选"
                        if lure
                        else "有正确词仍新增错"
                        if matched
                        else "无词且A_H2支持的新增错候选"
                        if history_h2
                        else "其他无词新增错"
                    )
                else:
                    event["transition"] = "持续错误" if event["A_error"] else "持续正确"
                event["failure_kind"] = (
                    "已修复"
                    if not event["B_error"]
                    else "删除"
                    if not hypothesis_b
                    else "与A相同"
                    if hypothesis_b == event_a["hypothesis"]
                    else "其他拼写"
                )
                events.append(event)
            metric_a, metric_b = [metrics_by_label[name][row_index] for name in ("A", label)]
            ref_a = [token for token in metric_a["TokenAlignment"] if token["TransToken"]]
            ref_b = [token for token in metric_b["TokenAlignment"] if token["TransToken"]]
            words_a, words_b = [[token["TransToken"] for token in refs] for refs in (ref_a, ref_b)]
            words_canonical = canonical[row_index]["TranscriptionForMetrics"].split()
            owners_a = reference_owners(metric_a, baseline_segments)
            canonical_owner = {}
            for operation, first_a, end_a, first_c, end_c in difflib.SequenceMatcher(
                None, words_a, words_canonical, autojunk=False
            ).get_opcodes():
                if operation == "equal":
                    canonical_owner.update(
                        {first_c + offset: owners_a[first_a + offset] for offset in range(end_c - first_c)}
                    )
            owner_positions = defaultdict(list)
            for position, owner in canonical_owner.items():
                owner_positions[owner].append(position)
            entity_positions = set()
            for start, end in alignment.entity_spans(canonical[row_index]):
                entity_positions.update(range(start, end))
            for name, refs, words in (("A", ref_a, words_a), (label, ref_b, words_b)):
                to_canonical = {}
                for operation, first, end, first_c, end_c in difflib.SequenceMatcher(
                    None, words, words_canonical, autojunk=False
                ).get_opcodes():
                    if operation == "equal":
                        to_canonical.update({first + offset: first_c + offset for offset in range(end - first)})
                for index, token in enumerate(refs):
                    if token["RecoToken"]:
                        continue
                    canonical_index = to_canonical.get(index)
                    segment = canonical_owner.get(canonical_index)
                    positions = owner_positions.get(segment, [])
                    offset = positions.index(canonical_index) if canonical_index in positions else None
                    boundary = (
                        "未知"
                        if offset is None
                        else "段首5词"
                        if offset < 5
                        else "段尾5词"
                        if offset >= len(positions) - 5
                        else "段中"
                    )
                    deletion_audit.append(
                        dict(
                            label=name,
                            dataset=row["asr_data_source"],
                            recording=identity(row)[1],
                            reference_index=canonical_index,
                            token=token["TransToken"],
                            entity=canonical_index in entity_positions if canonical_index is not None else None,
                            segment=segment,
                            boundary=boundary,
                            prompt_terms=len(groups_by_segment[segment]) if segment is not None else None,
                        )
                    )
        counts = Counter(event["transition"] for event in events)
        assert len(events) == 8584
        assert sum(event["A_error"] for event in events) == 736
        errors = sum(event["B_error"] for event in events)
        assert errors == sum(row["eer_n_err"] for row in rows_by_label[label])
        assert (
            errors
            == 736
            - counts["有词修复"]
            - counts["无词修复"]
            + counts["抄错词候选"]
            + counts["有正确词仍新增错"]
            + counts["无词且A_H2支持的新增错候选"]
            + counts["其他无词新增错"]
        )

        def summarize_match(field, events=events):
            return dict(
                covered=transitions([event for event in events if event[field]]),
                uncovered=transitions([event for event in events if not event[field]]),
                baseline_error_coverage=sum(event["A_error"] and event[field] for event in events),
                failed=Counter(
                    event["failure_kind"] for event in events if event[field] and event["A_error"] and event["B_error"]
                ),
            )

        comparison = Counter()
        for event in events:
            if not event["A_error"]:
                continue
            comparison["A错总数"] += 1
            comparison["历史oracle"] += event["prior_oracle"]
            comparison["实际覆盖历史oracle"] += event["strict"] and event["prior_oracle"]
            comparison["重放A覆盖历史oracle"] += event["replay_a_strict"] and event["prior_oracle"]
            comparison["重放A覆盖总数"] += event["replay_a_strict"]
            comparison["实际覆盖总数"] += event["strict"]
            comparison["实际新得覆盖"] += event["strict"] and not event["replay_a_strict"]
            comparison["实际丢失覆盖"] += not event["strict"] and event["replay_a_strict"]
            comparison["实际覆盖但无历史oracle"] += event["strict"] and not event["prior_oracle"]
        bins = {}
        for field in ("prompt_terms", "position", "age_segments", "prior_count", "dataset"):
            grouped = defaultdict(list)
            for event in events:
                if not event["strict"] or not event["A_error"]:
                    continue
                value = (
                    event[field]
                    if field == "dataset"
                    else bucket(
                        event[field],
                        {
                            "prompt_terms": [20, 50, 100, 200, 400, 1000],
                            "position": [10, 25, 50, 100, 200, 1000],
                            "age_segments": [1, 2, 5, 10, 50],
                            "prior_count": [0, 1, 2, 4, 10],
                        }[field],
                    )
                )
                grouped[value].append(event)
            bins[field] = {key: transitions(values) for key, values in grouped.items()}
        deletion_groups = {}
        for field in ("dataset", "boundary", "entity", "prompt_terms"):
            group = defaultdict(Counter)
            for deletion in deletion_audit:
                value = (
                    bucket(deletion[field], [20, 50, 100, 200, 400, 1000])
                    if field == "prompt_terms"
                    else str(deletion[field])
                )
                group[value][deletion["label"]] += 1
            deletion_groups[field] = {key: dict(values) for key, values in group.items()}
        summary = dict(
            label=label,
            total=transitions(events),
            transitions=dict(counts),
            strict=summarize_match("strict"),
            loose=summarize_match("loose"),
            literal_strict=summarize_match("literal_strict"),
            casefold_literal=summarize_match("casefold_literal"),
            replay=dict(comparison),
            bins=bins,
            deletion=deletion_groups,
            placement=dict(
                uncertain=sum(event["placement_uncertain"] for event in events),
                disagreement=sum(event["segment_disagrees"] for event in events),
                error_coverage_using_B_placement=sum(
                    event["A_error"] and event["strict_b_placement"] for event in events
                ),
                certain_error_coverage=sum(
                    event["A_error"] and event["strict"] and not event["placement_uncertain"] for event in events
                ),
            ),
            per_dataset={
                dataset: transitions([event for event in events if event["dataset"] == dataset]) for dataset in DATASETS
            },
        )
        outputs[label] = summary
        for suffix, data in (("events", events), ("segments", segments_audit), ("deletions", deletion_audit)):
            with gzip.open(ROOT / f"{label}-{suffix}.json.gz", "wt") as stream:
                json.dump(data, stream, ensure_ascii=False)
        examples = [event for event in events if event["A_error"] and event["strict"]]
        examples.extend(
            event
            for event in events
            if event["transition"] in {"抄错词候选", "有正确词仍新增错", "无词且A_H2支持的新增错候选"}
        )
        dump(f"{label}-examples.json", examples)
        print(label, json.dumps(summary["transitions"], ensure_ascii=False), flush=True)
    dump("summary.json", outputs)
    dump(
        "provenance.json",
        dict(
            scorer_sha256=digest,
            scorer="SpeechInsight 2.28.4 GetMetrics --nondisfluency -l en-us",
            alignment_sha256=hashlib.sha256(Path(alignment.__file__).read_bytes()).hexdigest(),
            normalization=dict(normalization),
            source=BASE,
            official_archive=ARCHIVE,
            cpu_only=True,
        ),
    )


if __name__ == "__main__":
    main()
