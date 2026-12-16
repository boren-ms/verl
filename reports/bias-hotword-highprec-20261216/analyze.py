"""远程单线程分析；仅使用已冻结的官方规范化和实际 prompt。"""

import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from filters import RULES, count_ngrams, near_phrase, render, select_all

OLD = Path(os.environ.get("DIAG_ROOT", "/tmp/bias-hotword-diagnosis-20261216"))
ROOT = Path(os.environ.get("HIGHPREC_ROOT", "/tmp/bias-hotword-highprec-20261216"))
sys.path.insert(0, str(OLD))

DATASETS = ("banking", "medical", "shiproom", "product", "meetings")
LABELS = ("A", "B1", "B2", "B3")


def load(name):
    if name.endswith(".gz"):
        with gzip.open(OLD / name, "rt") as stream:
            return json.load(stream)
    return json.loads((OLD / name).read_text())


def save(name, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if name.endswith(".gz"):
        with gzip.open(ROOT / name, "wt") as stream:
            stream.write(text)
    else:
        (ROOT / name).write_text(text)


def metric(errors, totals):
    equal = sum(100 * errors[dataset] / totals[dataset] for dataset in DATASETS) / 5
    return dict(equal=equal, weighted=100 * sum(errors.values()) / sum(totals.values()), errors=dict(errors))


def bin_name(value, upper):
    if value is None:
        return "未知"
    lower = 0
    for bound in upper:
        if value <= bound:
            return f"{lower}–{bound}"
        lower = bound + 1
    return f">{upper[-1]}"


def main():
    import diagnose
    from tokenizers import Tokenizer

    from recipe.phimm.agentic.hotword_rules import RuleSelector, hotword
    from recipe.phimm.reward.asr_response import get_hyp_text

    ROOT.mkdir(exist_ok=True)
    events = load("B2-events.json.gz")
    event_map = defaultdict(list)
    for event in events:
        event_map[(event["dataset"], event["recording"], event["segment"])].append(event)
    assert sum(event["A_error"] for event in events) == 736
    focus = [event for event in events if event["A_error"] and event["prior_oracle"]]
    assert len(focus) == 161
    assert sum(event["prior_generated"] for event in focus) == 73
    assert sum(event["strict"] and event["prior_generated"] for event in focus) == 48
    assert sum(event["strict"] and event["prior_generated"] and not event["B_error"] for event in focus) == 27
    rows, normalized = {}, {}
    for label in LABELS:
        current_rows = [json.loads(line) for line in (OLD / f"{label}.jsonl").open()]
        current_rows = [row for row in current_rows if row["asr_data_source"] in DATASETS]
        compact = load(f"{label}-segments.compact.json")
        cursor = 0
        rows[label], normalized[label] = {}, {}
        for row in current_rows:
            key = diagnose.identity(row)
            detail = json.loads(row["asr_detail"])
            count = len(detail["segment_outputs"])
            rows[label][key] = detail
            normalized[label][key] = [item["RecoForMetrics"].split() for item in compact[cursor : cursor + count]]
            cursor += count
        assert cursor == len(compact)
    mapping = load("normalization.json")
    totals = Counter(event["dataset"] for event in events)
    baseline = Counter(event["dataset"] for event in events if event["A_error"])
    biased = Counter(event["dataset"] for event in events if event["B_error"])
    fixes = [event for event in events if event["A_error"] and not event["B_error"] and event["strict"]]
    lures = [event for event in events if not event["A_error"] and event["B_error"] and event["lure"]]
    assert len(fixes) == 34 and len(lures) == 35
    fixes_by = Counter(event["dataset"] for event in fixes)
    lures_by = Counter(event["dataset"] for event in lures)
    residual = {
        dataset: biased[dataset] - baseline[dataset] + fixes_by[dataset] - lures_by[dataset] for dataset in DATASETS
    }
    tokenizer_path = Path("/tmp/dynamic-hotword-rules-v2-20261215/v3-tokenizer/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    token_cache = {"": 0}

    def tokens(groups):
        text = render(groups)
        if text not in token_cache:
            token_cache[text] = len(tokenizer.encode(text, add_special_tokens=False).ids)
        return token_cache[text]

    stats = {
        rule: dict(
            kept_fixes=Counter(),
            removed_lures=Counter(),
            covered=Counter(),
            covered_iii=Counter(),
            covered_ii=Counter(),
            terms=[],
            token_counts=[],
            forms=[],
        )
        for rule in RULES
    }
    retrieval, cases_iii, missing, segment_evidence, flags = [], [], [], [], []
    all_history = defaultdict(Counter)
    all_history_unique = defaultdict(set)
    unmatched_replay = []
    for recording_number, key in enumerate(rows["A"]):
        dataset, recording = key
        prompt_groups = [diagnose.entries(prompt) for prompt in rows["B2"][key]["previous_contexts"]]
        norm_groups = [[[mapping[form] for form in group] for group in groups] for groups in prompt_groups]
        primaries = sorted({group[0] for groups in norm_groups for group in groups})
        neighbours = defaultdict(set)
        by_words = defaultdict(list)
        for term in primaries:
            by_words[len(term.split())].append(term)
        for group in by_words.values():
            for index, left in enumerate(group):
                for right in group[index + 1 :]:
                    if near_phrase(left, right):
                        neighbours[left].add(right)
                        neighbours[right].add(left)
        record_events = [event for event in events if (event["dataset"], event["recording"]) == key]
        wanted = {form for groups in norm_groups for group in groups for form in group}
        wanted |= {event["reference"] for event in record_events}
        lengths = sorted({len(form.split()) for form in wanted if form})
        counts = {label: [count_ngrams(part, wanted, lengths) for part in normalized[label][key]] for label in LABELS}
        history, source_support = Counter(), Counter()
        history_by_label = {label: Counter() for label in LABELS}
        seen_reference = set()
        selector = RuleSelector("r4", 1000)
        for segment, (raw, forms) in enumerate(zip(prompt_groups, norm_groups, strict=True)):
            selected, cluster_sizes = select_all(
                raw, forms, neighbours, history, source_support, normalized["A"][key][segment]
            )
            assert selected["R4原表"] == raw
            kept = {rule: {mapping[form] for group in chosen for form in group} for rule, chosen in selected.items()}
            reference_candidates = {form for form in seen_reference if history_by_label["A"][form]}
            for label, name in (("B2", "R4实际"), ("B3", "R6实际")):
                actual = diagnose.entries(rows[label][key]["previous_contexts"][segment])
                actual_forms = {mapping[form] for group in actual for form in group}
                own_candidates = {form for form in seen_reference if history_by_label[label][form]}
                for criterion, candidates in (("共同A历史", reference_candidates), ("各自历史", own_candidates)):
                    for reference in candidates:
                        identifier = (dataset, recording, segment, reference)
                        all_history_unique[(name, criterion, "opportunities")].add(identifier)
                        all_history_unique[(name, criterion, "covered")].add(
                            identifier
                        ) if reference in actual_forms else None
            replay_entries = selector.entries()[:1000]
            replay_raw = [list(entry.forms) for entry in replay_entries]
            if replay_raw != raw:
                unmatched_replay.append(dict(dataset=dataset, recording=recording, segment=segment))
            for rule, chosen in selected.items():
                state = stats[rule]
                state["terms"].append(len(chosen))
                state["forms"].append(sum(map(len, chosen)))
                state["token_counts"].append(tokens(chosen))
            segment_evidence.append(
                dict(
                    dataset=dataset,
                    recording=recording,
                    segment=segment,
                    rules={
                        rule: dict(terms=len(chosen), tokens=tokens(chosen), forms=sum(map(len, chosen)))
                        for rule, chosen in selected.items()
                    },
                )
            )
            for event in event_map[(dataset, recording, segment)]:
                reference = event["reference"]
                historical = event["A_error"] and event["prior_oracle"]
                fixed = event["A_error"] and not event["B_error"] and event["strict"]
                lure = not event["A_error"] and event["B_error"] and event["lure"]
                event_flags = {}
                for rule in RULES:
                    has_correct = reference in kept[rule]
                    if historical:
                        stats[rule]["covered"][dataset] += has_correct
                        stats[rule]["covered_iii" if event["prior_generated"] else "covered_ii"][dataset] += has_correct
                    if fixed:
                        stats[rule]["kept_fixes"][dataset] += has_correct
                    if lure:
                        stats[rule]["removed_lures"][dataset] += event["B_hypothesis"] not in kept[rule]
                    event_flags[rule] = dict(correct=has_correct, lure_present=event["B_hypothesis"] in kept[rule])
                if historical or fixed or lure:
                    flags.append(
                        dict(
                            dataset=dataset,
                            recording=recording,
                            segment=segment,
                            entity_index=event["entity_index"],
                            reference=reference,
                            historical=historical,
                            fixed=fixed,
                            lure=lure,
                            rules=event_flags,
                        )
                    )
                for label, name in (("B2", "R4实际"), ("B3", "R6实际")):
                    actual_forms = (
                        kept["R4原表"]
                        if label == "B2"
                        else {
                            mapping[form]
                            for group in diagnose.entries(rows[label][key]["previous_contexts"][segment])
                            for form in group
                        }
                    )
                    for criterion, prior in (
                        ("共同A历史", history_by_label["A"]),
                        ("各自历史", history_by_label[label]),
                    ):
                        if reference in seen_reference and prior[reference]:
                            all_history[(name, criterion)]["occurrences"] += 1
                            all_history[(name, criterion)]["covered"] += reference in actual_forms
                if not historical:
                    continue
                basic = {
                    name: event.get(name)
                    for name in (
                        "dataset",
                        "recording",
                        "entity_index",
                        "segment",
                        "reference",
                        "display_reference",
                        "A_hypothesis",
                        "B_hypothesis",
                        "B_error",
                        "strict",
                        "entity_type",
                        "position",
                        "prompt_terms",
                        "prompt_spelling",
                        "placement_uncertain",
                        "prior_generated",
                        "failure_kind",
                        "reference_phrase_in_B_alignment",
                        "B_spacing_only",
                        "age_segments_alias",
                    )
                }
                if not event["prior_generated"]:
                    before, after, same = [], [], []
                    for label in LABELS:
                        for other, part in enumerate(counts[label]):
                            if part[reference]:
                                item = dict(
                                    label=label,
                                    segment=other,
                                    count=part[reference],
                                    output=get_hyp_text(rows[label][key]["segment_outputs"][other]),
                                )
                                (before if other < segment else after if other > segment else same).append(item)
                    basic.update(
                        before=before,
                        after=after,
                        same=same,
                        found_before=bool(before),
                        found_after=bool(after),
                        found_same=bool(same),
                    )
                    retrieval.append(basic)
                else:
                    basic["B2_history_correct"] = bool(history_by_label["B2"][reference])
                    basic["historical_spelling_count"] = history_by_label["B2"][reference]
                    similar = [
                        group
                        for group, normalized_group in zip(raw, forms, strict=True)
                        if any(near_phrase(reference, form) for form in normalized_group)
                    ]
                    basic["similar_entries"] = similar
                    basic["similar_spellings"] = sorted({mapping[form] for group in similar for form in group})
                    basic["variants"] = len({mapping[group[0]] for group in similar})
                    basic["prompt_tokens"] = tokens(raw)
                    if not event["strict"]:
                        if not basic["B2_history_correct"]:
                            reason = "B2自身历史从未出现完整正确写法"
                        else:
                            unselected = set(selector.active) - {entry.key for entry in replay_entries}
                            discarded = [hotword(term, term).forms for term in sorted(unselected)]
                            normalized_discarded = {
                                mapping[form] for group in discarded for form in group if form in mapping
                            }
                            reason = (
                                "R2相近拼写代表词替换"
                                if reference in normalized_discarded
                                else "候选抽取未保留完整正确写法"
                            )
                            basic["unselected_keys"] = sorted(unselected)
                        basic["missing_reason"] = reason
                        basic["B2_history_examples"] = [
                            dict(segment=earlier, output=get_hyp_text(rows["B2"][key]["segment_outputs"][earlier]))
                            for earlier in range(segment)
                            if counts["B2"][earlier][reference]
                        ][-3:]
                        missing.append(basic)
                    cases_iii.append(basic)
            seen_reference.update(event["reference"] for event in event_map[(dataset, recording, segment)])
            selector.observe(get_hyp_text(rows["B2"][key]["segment_outputs"][segment]))
            for source, label in enumerate(LABELS):
                part = counts[label][segment]
                history.update(part)
                history_by_label[label].update(part)
                for form in part:
                    source_support[form] |= 1 << source
        print("录音", recording_number + 1, recording, flush=True)
    assert len(retrieval) == 88 and len(cases_iii) == 73 and len(missing) == 25
    assert not unmatched_replay, unmatched_replay[:3]
    assert len(segment_evidence) == 3889
    result_rules = {}
    for rule, state in stats.items():
        estimate = Counter(
            {
                dataset: baseline[dataset]
                - state["kept_fixes"][dataset]
                + lures_by[dataset]
                - state["removed_lures"][dataset]
                + residual[dataset]
                for dataset in DATASETS
            }
        )
        result_rules[rule] = dict(
            kept_fixes=sum(state["kept_fixes"].values()),
            removed_lures=sum(state["removed_lures"].values()),
            covered=sum(state["covered"].values()),
            covered_iii=sum(state["covered_iii"].values()),
            covered_ii=sum(state["covered_ii"].values()),
            mean_terms=sum(state["terms"]) / len(state["terms"]),
            max_terms=max(state["terms"]),
            mean_forms=sum(state["forms"]) / len(state["forms"]),
            max_forms=max(state["forms"]),
            mean_tokens=sum(state["token_counts"]) / len(state["token_counts"]),
            max_tokens=max(state["token_counts"]),
            estimate=metric(estimate, totals),
            by_dataset={
                dataset: {
                    name: state[name][dataset]
                    for name in ("kept_fixes", "removed_lures", "covered", "covered_iii", "covered_ii")
                }
                for dataset in DATASETS
            },
        )
    assert result_rules["R4原表"]["kept_fixes"] == 34
    assert result_rules["R4原表"]["removed_lures"] == 0
    assert result_rules["R4原表"]["estimate"]["errors"] == dict(biased)
    bins = {field: defaultdict(Counter) for field in ("表长", "位置", "类型", "同簇写法数")}
    for event in cases_iii:
        if not event["strict"]:
            continue
        keys = dict(
            表长=bin_name(event["prompt_terms"], [50, 100, 200]),
            位置=bin_name(event["position"], [10, 25, 50, 100]),
            类型=event["entity_type"],
            同簇写法数=str(event["variants"]),
        )
        for field, value in keys.items():
            bins[field][value]["total"] += 1
            bins[field][value]["fixed"] += not event["B_error"]
    all_history_result = []
    for (name, criterion), state in all_history.items():
        all_history_result.append(
            dict(
                selector=name,
                criterion=criterion,
                **state,
                unique_opportunities=len(all_history_unique[(name, criterion, "opportunities")]),
                unique_covered=len(all_history_unique[(name, criterion, "covered")]),
            )
        )
    recovery = {}
    for dataset in (*DATASETS, "合计"):
        selected = [event for event in retrieval if dataset == "合计" or event["dataset"] == dataset]
        recovery[dataset] = dict(
            total=len(selected),
            **{
                field: sum(event[field] for event in selected)
                for field in ("found_before", "found_after", "found_same")
            },
            any=sum(event["found_before"] or event["found_after"] or event["found_same"] for event in selected),
            before_or_after=sum(event["found_before"] or event["found_after"] for event in selected),
            later_only=sum(not event["found_before"] and event["found_after"] for event in selected),
            current_only=sum(
                not event["found_before"] and not event["found_after"] and event["found_same"] for event in selected
            ),
        )
    result = dict(
        baseline=metric(baseline, totals),
        B2=metric(biased, totals),
        totals=dict(totals),
        focus=161,
        group_ii=88,
        group_iii=73,
        recovery=recovery,
        rules=result_rules,
        residual_by_dataset=residual,
        missing_reasons=Counter(event["missing_reason"] for event in missing),
        iii_bins=bins,
        all_history=all_history_result,
        replay_mismatches=len(unmatched_replay),
        placement_uncertain=sum(event["placement_uncertain"] for event in focus),
        tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        inputs={
            name: hashlib.sha256((OLD / name).read_bytes()).hexdigest()
            for name in (
                "B2-events.json.gz",
                "normalization.json",
                "A-segments.compact.json",
                "B1-segments.compact.json",
                "B2-segments.compact.json",
                "B3-segments.compact.json",
            )
        },
    )
    save("summary.json", result)
    save("retrieval-88.json", retrieval)
    save("history-cases-73.json", cases_iii)
    save("missing-25.json", missing)
    save("segments.json.gz", segment_evidence)
    save("event-flags.json.gz", flags)
    print(
        json.dumps(dict(recovery=recovery, rules=result_rules, missing=result["missing_reasons"]), ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
