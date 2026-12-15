import argparse
import gzip
import hashlib
import json
import os
import pickle
import sys
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import simulate_remote as base
from collector import rank_table, variant_neighbours
from rules import RULES, extract, normalization_inputs, shown


def norm_setup(suite, terms):
    forms = sorted({form for term in terms for form in normalization_inputs(term)})
    cache_path = base.WORK / (suite + "-normalization.json")
    previous = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [term for term in forms if term not in previous]
    if suite == "eer":
        historical = base.load_module("eer_normalize", base.EER / "analyze.py")
        historical.ROOT = base.WORK
        digest = hashlib.sha256(json.dumps(missing).encode()).hexdigest()[:16]
        scored = historical.batch_score([("", form) for form in missing], "terms-" + digest, base.EER / "pack") if missing else []
        mapping = {term: tuple(item["RecoForMetrics"].split()) for term, item in zip(missing, scored, strict=True)}
        mapping.update({term: tuple(value) for term, value in previous.items()})
    else:
        sys.path.insert(0, str(base.LONG))
        from legacy_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
        normalizer = _HFEnglishTextNormalizer()
        mapping = {term: tuple(normalizer(term).split()) for term in forms}
    base.dump(cache_path, mapping)
    return mapping


def prepare(suite):
    base.RULES = ("R2",)
    records, audits, old_mapping, stopwords = base.prepare_eer() if suite == "eer" else base.prepare_openlong()
    from recipe.phimm.reward.asr_response import get_hyp_text
    raw = {}
    if suite == "eer":
        paths = [(model, base.EER / (model + ".jsonl")) for model in ("v3", "A")]
    else:
        paths = [(corpus, base.LONG / (corpus + ".jsonl")) for corpus in ("earnings21", "earnings22", "coraal")]
    for label, path in paths:
        rows, _ = base.read_decode(path, {"banking", "medical", "shiproom", "product", "meetings"} if suite == "eer" else None)
        for row, detail in rows:
            identity = detail["extra_info"]["id"] if suite == "eer" else detail["extra_info"]["parent_audio_path"]
            raw[(label, identity)] = [get_hyp_text(output, **({} if suite == "eer" else {"version": 2609})) for output in detail["segment_outputs"]]
    terms = set()
    for index, record in enumerate(records):
        texts = raw[(record["dataset"].split("/")[0], record["id"])]
        record["raw"] = texts
        extracted = [extract(text) for text in texts]
        record["extracted"] = {rule: [part[rule] for part in extracted] for rule in RULES}
        terms.update(term for part in extracted for values in part.values() for term in values)
        if index % 20 == 0:
            print("抽词", suite, index, flush=True)
    return records, audits, norm_setup(suite, terms), stopwords


def simulate(record, mapping, stopwords):
    hypotheses = record["hypotheses"]
    reference = record["reference"]
    previous_words = set()
    past = []
    for part in record.get("prior_hypotheses", hypotheses):
        past.append(previous_words.copy())
        previous_words.update(part)
    events = defaultdict(list)
    for event in record["events"]:
        if event["segment"] is not None:
            events[event["segment"]].append(event)
    output = {}
    max_tables = {}
    hits = []
    reference_sets = {}
    hypothesis_counts = {}
    baseline_parts = record["extracted"]["R2"]
    baseline_total = sum(baseline_parts, Counter())
    baseline_neighbours = variant_neighbours(baseline_total)
    baseline_positions = defaultdict(list)
    for segment, part in enumerate(baseline_parts):
        for term in part:
            baseline_positions[term].append(segment)
    for rule in RULES:
        extracted = record["extracted"][rule]
        total = sum(extracted, Counter())
        forms = {term: {mapping[value] for value in ([term] if rule == "R2" else normalization_inputs(term)) if mapping[value]} for term in total}
        lengths = {len(phrase) for values in forms.values() for phrase in values}
        for size in lengths:
            if size not in reference_sets:
                reference_sets[size] = {tuple(reference[index:index + size]) for index in range(len(reference) - size + 1)}
        correct_forms = {term: {phrase for phrase in values if phrase in reference_sets[len(phrase)]} for term, values in forms.items()}
        positions = defaultdict(list)
        for segment, part in enumerate(extracted):
            for term in part:
                positions[term].append(segment)
        for mode in ("stream", "two_pass"):
            key = mode + "/" + rule
            count = Counter(errors=record["errors"], denominator=record["denominator"], reference_words=len(reference), recordings=1)
            history = Counter()
            baseline_history = Counter()
            recency = {}
            used = set()
            for segment in range(len(hypotheses)):
                active = history if mode == "stream" else total - extracted[segment]
                baseline_active = baseline_history if mode == "stream" else baseline_total - baseline_parts[segment]
                baseline_recency = recency if mode == "stream" else {term: baseline_positions[term][-1] if baseline_positions[term][-1] != segment else baseline_positions[term][-2] for term in baseline_active}
                table = rank_table(baseline_active, baseline_recency, baseline_neighbours, 1)
                if rule != "R2":
                    table += sorted(set(active) - set(baseline_active))
                used.update(table)
                correct = sum(bool(correct_forms[term]) for term in table)
                count.update(prompts=1, entries=len(table), correct_entries=correct, wrong_entries=len(table) - correct)
                count["display_correct_entries"] += sum(bool(mapping[term]) and mapping[term] in reference_sets[len(mapping[term])] for term in table)
                count["normalized_form_entries"] += sum(len(forms[term]) for term in table)
                count["normalized_form_correct"] += sum(len(correct_forms[term]) for term in table)
                count["table_words"] += sum(len(mapping[term]) for term in table)
                count["wrong_table_words"] += sum(len(mapping[term]) for term in table if not correct_forms[term])
                if key not in max_tables or len(table) > len(max_tables[key]["table"]):
                    source_segments = {term: positions[term][bisect_left(positions[term], segment) - 1] if mode == "stream" else positions[term][-1] if positions[term][-1] != segment else positions[term][-2] for term in table}
                    max_tables[key] = dict(dataset=record["dataset"], recording=record["id"], segment=segment, table=[])
                    max_tables[key]["table"] = [dict(key=term, display=shown(term, record["raw"][source_segments[term]]), source_segment=source_segments[term], normalized=[" ".join(phrase) for phrase in sorted(forms[term])]) for term in table]
                available = {phrase for term in table for phrase in correct_forms[term]}
                available_words = {word for phrase in available for word in phrase}
                wrong = [term for term in table if not correct_forms[term]]
                count["wrong_prompt_exposures"] += len(wrong)
                for size in lengths:
                    if (segment, size) not in hypothesis_counts:
                        hypothesis_counts[segment, size] = Counter(tuple(hypotheses[segment][index:index + size]) for index in range(len(hypotheses[segment]) - size + 1))
                count["observed_wrong_copies"] += sum(max((hypothesis_counts[segment, len(phrase)][phrase] for phrase in forms[term]), default=0) for term in wrong)
                for event in events[segment]:
                    if record["metric"] == "EER":
                        if not event["error"]:
                            continue
                        entity = tuple(event["reference"].split())
                        strict = entity in available
                        loose = bool((set(entity) - stopwords) & available_words)
                        oracle = event["supports"]["全部历史-oracle"]
                        oracle_loose = event["supports"]["全部历史-oracle-宽松"]
                        generated = event["supports"]["全部历史-generated"]
                        count["generated_covered"] += strict and generated
                        if strict:
                            hits.append(dict(rule=rule, mode=mode, recording=record["id"], entity_index=event["entity_index"]))
                    else:
                        eligible = set(event["reference_words"]) - stopwords
                        strict = bool(eligible & available_words)
                        loose = strict
                        oracle = bool(eligible & past[segment])
                        oracle_loose = oracle
                    count["fixed_strict"] += strict
                    count["fixed_loose"] += loose
                    count["covered_strict"] += strict and oracle
                    count["covered_loose"] += loose and oracle_loose
                if mode == "stream":
                    history.update(extracted[segment])
                    baseline_history.update(baseline_parts[segment])
                    recency.update({term: segment for term in baseline_parts[segment]})
            if record["metric"] == "EER":
                count["oracle_strict"] = sum(event["error"] and event["supports"]["全部历史-oracle"] for event in record["events"])
                count["oracle_loose"] = sum(event["error"] and event["supports"]["全部历史-oracle-宽松"] for event in record["events"])
                count["generated_oracle"] = sum(event["error"] and event["supports"]["全部历史-generated"] for event in record["events"])
            else:
                count["oracle_strict"] = sum(bool((set(event["reference_words"]) - stopwords) & past[event["segment"]]) for event in record["events"])
                count["oracle_loose"] = count["oracle_strict"]
            count.update(unique_entries=len(used), unique_correct=sum(bool(correct_forms[term]) for term in used))
            count["max_entries"] = len(max_tables[key]["table"])
            output[key] = count
    return output, max_tables, hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("eer", "openlong"))
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    started = time.time()
    records, audits, mapping, stopwords = prepare(args.suite)
    with gzip.open(base.WORK / (args.suite + "-prepared.pkl.gz"), "wb") as stream:
        pickle.dump((records, mapping, stopwords), stream)
    totals = defaultdict(lambda: defaultdict(Counter))
    maxima = {}
    hits = []
    for index, record in enumerate(records):
        values, tables, hit = simulate(record, mapping, stopwords)
        hits.extend(dict(dataset=record["dataset"], **item) for item in hit)
        for scope in (record["dataset"], record["dataset"].split("/")[0] if args.suite == "eer" else "OpenLong"):
            for key, counts in values.items():
                maximum = totals[scope][key]["max_entries"]
                totals[scope][key].update(counts)
                totals[scope][key]["max_entries"] = max(maximum, counts["max_entries"])
                identity = scope + "/" + key
                if identity not in maxima or len(tables[key]["table"]) > len(maxima[identity]["table"]):
                    maxima[identity] = tables[key]
        if index % 10 == 0:
            print("模拟", args.suite, index, round(time.time() - started, 1), flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    for item in maxima.values():
        table = item["table"]
        display_prompt = "Keywords: " + ", ".join(entry["display"] for entry in table)
        dual_prompt = "Keywords: " + "; ".join(entry["display"] + " [" + " | ".join(entry["normalized"]) + "]" for entry in table)
        item["display_tokens"] = len(tokenizer.encode(display_prompt, add_special_tokens=False))
        item["dual_tokens"] = len(tokenizer.encode(dual_prompt, add_special_tokens=False))
        item["display_prompt"] = display_prompt
        item["dual_prompt"] = dual_prompt
    base.dump(base.WORK / (args.suite + "-summary-v2.json"), dict(datasets={scope: {key: base.summarize(count) for key, count in combinations.items()} for scope, combinations in totals.items()}, audits=audits, elapsed_seconds=time.time() - started, cpu_affinity=sorted(os.sched_getaffinity(0)), stopwords=sorted(stopwords)))
    for suffix, value in (("max-tables", maxima), ("hits", hits)):
        with gzip.open(base.WORK / (args.suite + "-" + suffix + ".json.gz"), "wt") as stream:
            json.dump(value, stream, ensure_ascii=False)
    print("完成", args.suite, time.time() - started, flush=True)


if __name__ == "__main__":
    main()
