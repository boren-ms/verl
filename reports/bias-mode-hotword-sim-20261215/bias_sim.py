"""直接调用现成 ContextPrompt 的 CPU 流式离线模拟。"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import simulate_remote as base
from collector import rank_table, variant_neighbours
from rules import normalization_inputs, shown


ROOT = Path(__file__).resolve().parent
PREVIOUS = Path(os.environ.get("PREVIOUS_REPORT", "/tmp/dynamic-hotword-rules-v2-20261215"))
SOURCE = Path(os.environ.get("CONTEXT_PROMPT_SOURCE", "/root/code/verl/plugins/phimm/src/recipe/phimm/agentic/context_prompt.py"))
CONFIGS = [(history, terms) for history in (2, 4, 1000) for terms in (-1, 50, 100, 200)]


def load_context(path=SOURCE):
    specification = importlib.util.spec_from_file_location("existing_context_prompt", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def name(history, terms):
    return f"bias-H{history}-T{terms}"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def normalize_displays(suite, displays):
    path = ROOT / (suite + "-bias-normalization.json")
    previous = json.loads(path.read_text()) if path.exists() else {}
    missing = sorted(displays - previous.keys())
    if suite == "eer":
        historical = base.load_module("eer_normalize_bias", base.EER / "analyze.py")
        historical.ROOT = ROOT
        digest = hashlib.sha256(json.dumps(missing).encode()).hexdigest()[:16]
        scored = historical.batch_score([("", form) for form in missing], "bias-terms-" + digest, base.EER / "pack") if missing else []
        previous.update({term: item["RecoForMetrics"].split() for term, item in zip(missing, scored, strict=True)})
    else:
        sys.path.insert(0, str(base.LONG))
        from legacy_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer

        normalizer = _HFEnglishTextNormalizer()
        previous.update({term: normalizer(term).split() for term in missing})
    write_json(path, previous)
    return {term: tuple(words) for term, words in previous.items()}


def scopes(record, suite):
    return (record["dataset"], record["dataset"].split("/")[0] if suite == "eer" else "OpenLong")


def baseline_tables(record):
    baseline = record["extracted"]["R2"]
    neighbours = variant_neighbours(sum(baseline, Counter()))
    history = Counter()
    active = Counter()
    recency = {}
    sources = {}
    result = []
    for segment in range(len(record["raw"])):
        table = rank_table(history, recency, neighbours, 1)
        expanded = table + sorted(set(active) - set(history))
        result.append({
            "R2": [(term, shown(term, record["raw"][sources[term]])) for term in table],
            "R4": [(term, shown(term, record["raw"][sources[term]])) for term in expanded],
        })
        history.update(baseline[segment])
        active.update(record["extracted"]["R4"][segment])
        recency.update({term: segment for term in baseline[segment]})
        sources.update({term: segment for term in record["extracted"]["R4"][segment]})
    return result


def simulate_record(record, suite, context, bias_mapping, old_mapping, stopwords, tokenizer):
    raw = record["raw"]
    reference = record["reference"]
    baseline = baseline_tables(record)
    states = {name(history, terms): context.ContextPrompt("bias", max_history=history, max_terms=terms) for history, terms in CONFIGS}
    keys = ["R2", "R4", *states]
    totals = {key: Counter(errors=record["errors"], denominator=record["denominator"], reference_words=len(reference), recordings=1) for key in keys}
    maxima = {key: {"max_entries": 0, "max_tokens": 0, "max_token_table": None} for key in keys}
    reference_sets = {}
    term_cache = {}
    events = defaultdict(list)
    hits = []
    witnesses = []
    previous = set()

    def normalized_entry(rule, term, display):
        identity = (rule, term, display)
        if identity not in term_cache:
            display_form = bias_mapping[display.lower()]
            if rule.startswith("bias"):
                forms = {display_form} - {()}
            else:
                forms = {old_mapping[value] for value in ([term] if rule == "R2" else normalization_inputs(term)) if old_mapping[value]}
            for phrase in forms | {display_form}:
                size = len(phrase)
                if size not in reference_sets:
                    reference_sets[size] = {tuple(reference[index:index + size]) for index in range(len(reference) - size + 1)}
            correct_forms = {phrase for phrase in forms if phrase in reference_sets[len(phrase)]}
            term_cache[identity] = (forms, correct_forms, bool(display_form) and display_form in reference_sets[len(display_form)], display_form)
        return term_cache[identity]

    for event_index, event in enumerate(record["events"]):
        if event["segment"] is not None and (suite != "eer" or event["error"]):
            events[event["segment"]].append((event_index, event))
    for segment, text in enumerate(raw):
        grouped = defaultdict(list)
        for key in keys:
            table = baseline[segment][key] if key in ("R2", "R4") else [(term, term) for term in states[key].terms]
            grouped[("R4" if key == "R4" else "R2" if key == "R2" else "bias", tuple(table))].append(key)
        segment_hits = {}
        hypothesis_counts = {}
        for (rule, table), related_keys in grouped.items():
            entries = [normalized_entry(rule, term, display) for term, display in table]
            available = {phrase for forms, correct, display_correct, display_form in entries for phrase in correct}
            available_words = {word for phrase in available for word in phrase}
            wrong = [forms for forms, correct, display_correct, display_form in entries if not correct]
            for size in {len(phrase) for forms in wrong for phrase in forms}:
                if size not in hypothesis_counts:
                    words = record["hypotheses"][segment]
                    hypothesis_counts[size] = Counter(tuple(words[index:index + size]) for index in range(len(words) - size + 1))
            copies = sum(max((hypothesis_counts[len(phrase)][phrase] for phrase in forms), default=0) for forms in wrong)
            prompt = states[related_keys[0]].prompt if rule == "bias" else ("Keywords: " + ", ".join(display for term, display in table)) if table else ""
            tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            count = Counter(prompts=1, entries=len(table), correct_entries=len(table) - len(wrong), wrong_entries=len(wrong), display_correct_entries=sum(entry[2] for entry in entries), wrong_prompt_exposures=len(wrong), observed_wrong_copies=copies, prompts_over_4096=int(tokens > 4096))
            covered_ids = set()
            for event_index, event in events[segment]:
                if suite == "eer":
                    entity = tuple(event["reference"].split())
                    strict = entity in available
                    loose = bool((set(entity) - stopwords) & available_words)
                    oracle = event["supports"]["全部历史-oracle"]
                    oracle_loose = event["supports"]["全部历史-oracle-宽松"]
                    generated = event["supports"]["全部历史-generated"]
                    count["generated_covered"] += strict and generated
                else:
                    eligible = set(event["reference_words"]) - stopwords
                    strict = bool(eligible & available_words)
                    loose = strict
                    oracle = bool(eligible & previous)
                    oracle_loose = oracle
                count["fixed_strict"] += strict
                count["fixed_loose"] += loose
                count["covered_strict"] += strict and oracle
                count["covered_loose"] += loose and oracle_loose
                if strict:
                    covered_ids.add(event_index)
                    for key in related_keys:
                        hits.append(dict(setting=key, recording=record["id"], dataset=record["dataset"], event_index=event_index, entity_index=event.get("entity_index"), reference=event.get("reference", " ".join(event.get("reference_words", []))), segment=segment, in_strict_oracle=oracle))
            for key in related_keys:
                totals[key].update(count)
                maxima[key]["max_entries"] = max(maxima[key]["max_entries"], len(table))
                if tokens > maxima[key]["max_tokens"]:
                    maxima[key].update(max_tokens=tokens, max_token_table=dict(recording=record["id"], dataset=record["dataset"], segment=segment, entries=len(table), prompt=prompt, table=[dict(key=term, display=display) for term, display in table]))
                segment_hits[key] = covered_ids
        comparison = name(1000, -1)
        for direction, chosen, other in (("bias_only", comparison, "R4"), ("R4_only", "R4", comparison)):
            for event_index in sorted(segment_hits[chosen] - segment_hits[other]):
                event = record["events"][event_index]
                if suite == "eer":
                    entity = tuple(event["reference"].split())
                    selected_table = baseline[segment][chosen] if chosen == "R4" else [(term, term) for term in states[chosen].terms]
                    support = [(term, display) for term, display in selected_table if entity in normalized_entry("R4" if chosen == "R4" else "bias", term, display)[1]]
                    witnesses.append(dict(direction=direction, dataset=record["dataset"], recording=record["id"], segment=segment, entity_index=event["entity_index"], reference=event["reference"], support=support, history=raw[:segment]))
        for state in states.values():
            state.observe(text)
        previous.update(record.get("prior_hypotheses", record["hypotheses"])[segment])
    for key in keys:
        if suite == "eer":
            totals[key]["oracle_strict"] = sum(event["error"] and event["supports"]["全部历史-oracle"] for event in record["events"])
            totals[key]["oracle_loose"] = sum(event["error"] and event["supports"]["全部历史-oracle-宽松"] for event in record["events"])
            totals[key]["generated_oracle"] = sum(event["error"] and event["supports"]["全部历史-generated"] for event in record["events"])
        else:
            past = set()
            oracle = 0
            for segment in range(len(raw)):
                oracle += sum(bool((set(event["reference_words"]) - stopwords) & past) for event_index, event in events[segment])
                past.update(record.get("prior_hypotheses", record["hypotheses"])[segment])
            totals[key]["oracle_strict"] = oracle
            totals[key]["oracle_loose"] = oracle
    return totals, maxima, hits, witnesses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("eer", "openlong"))
    parser.add_argument("--tokenizer", default="/tmp/hotword-route-20261215/tokenizer")
    args = parser.parse_args()
    started = time.time()
    context = load_context()
    with gzip.open(PREVIOUS / (args.suite + "-prepared.pkl.gz"), "rb") as stream:
        records, old_mapping, stopwords = pickle.load(stream)
    assert max(len(record["raw"]) for record in records) <= 1000
    displays = set()
    for record in records:
        for text in record["raw"]:
            excluded = context.COMMON_WORD_KEYS | context.FILLER_WORD_KEYS
            displays.update(term.lower() for term in context._bias_terms(text, excluded, True))
        for tables in baseline_tables(record):
            displays.update(display.lower() for table in tables.values() for term, display in table)
    print("待规范化写法", args.suite, len(displays), flush=True)
    mapping = normalize_displays(args.suite, displays)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    totals = defaultdict(lambda: defaultdict(Counter))
    maxima = defaultdict(dict)
    hits = []
    examples = []
    for index, record in enumerate(records):
        values, tables, record_hits, witnesses = simulate_record(record, args.suite, context, mapping, old_mapping, stopwords, tokenizer)
        hits.extend(record_hits)
        examples.extend(witnesses)
        for scope in scopes(record, args.suite):
            for key, counts in values.items():
                totals[scope][key].update(counts)
                value = maxima[scope].setdefault(key, dict(max_entries=0, max_tokens=0, max_token_table=None))
                value["max_entries"] = max(value["max_entries"], tables[key]["max_entries"])
                if tables[key]["max_tokens"] > value["max_tokens"]:
                    value.update(max_tokens=tables[key]["max_tokens"], max_token_table=tables[key]["max_token_table"])
        if index % 10 == 0:
            print("模拟", args.suite, index, len(records), round(time.time() - started, 1), flush=True)
            write_json(ROOT / (args.suite + "-progress.json"), dict(record=index, total=len(records), elapsed_seconds=time.time() - started))
    result = {}
    for scope, settings in totals.items():
        result[scope] = {}
        for key, counts in settings.items():
            counts["max_entries"] = maxima[scope][key]["max_entries"]
            value = base.summarize(counts)
            value["max_tokens"] = maxima[scope][key]["max_tokens"]
            value["display_precision_pct"] = 100 * value["display_correct_entries"] / value["entries"] if value["entries"] else 100
            result[scope][key] = value
    write_json(ROOT / (args.suite + "-summary.json"), dict(datasets=result, elapsed_seconds=time.time() - started, max_segments_per_recording=max(len(record["raw"]) for record in records), context_source=str(SOURCE), context_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), prepared_sha256=hashlib.sha256((PREVIOUS / (args.suite + "-prepared.pkl.gz")).read_bytes()).hexdigest()))
    for suffix, value in (("maxima", dict(maxima)), ("hits", hits), ("examples", examples)):
        with gzip.open(ROOT / (args.suite + "-" + suffix + ".json.gz"), "wt") as stream:
            json.dump(value, stream, ensure_ascii=False)
    print("完成", args.suite, round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
