import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from collector import COMMON, candidates, contains, phrase_occurrences, rank_table, variant_neighbours


RULES = ("R1", "R2", "R3")
CAPS = (25, 50, 100, 0)
WORK = Path(__file__).resolve().parent
EER = Path("/tmp/eer-history-keyword-oracle-20261215")
LONG = Path("/tmp/hotword-route-20261215")
SIDECARS = Path("/tmp/context-keyword-preflight-20261214")


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_fields(value, prefix="", found=None):
    found = found if found is not None else Counter()
    if isinstance(value, dict):
        for key, child in value.items():
            path = prefix + "." + key if prefix else key
            if re.search(r"log.?prob|confidence|entropy|token.?score|sequence.?score", key, re.I):
                found[path] += 1
            audit_fields(child, path, found)
    elif isinstance(value, list):
        for child in value:
            audit_fields(child, prefix + "[]", found)
    return found


def read_decode(path, selected=None):
    rows = []
    audit = Counter()
    output_types = Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if selected and row["asr_data_source"] not in selected:
            continue
        detail = json.loads(row["asr_detail"])
        audit_fields(row, found=audit)
        audit_fields(detail, "asr_detail", audit)
        output_types.update(type(output).__name__ for output in detail["segment_outputs"])
        rows.append((row, detail))
    return rows, dict(fields=dict(audit), segment_output_types=dict(output_types), recordings=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def map_owners(reference, parts):
    flat = [word for part in parts for word in part]
    owners = [index for index, part in enumerate(parts) for word in part]
    if flat == reference:
        return owners, False
    result = [0] * len(reference)
    for tag, source_start, source_end, target_start, target_end in Levenshtein.opcodes(flat, reference):
        for index in range(target_start, target_end):
            source = min(source_start + min(index - target_start, max(source_end - source_start - 1, 0)), len(owners) - 1)
            result[index] = owners[source] if owners else 0
    return result, True


def prepare_eer():
    historical = load_module("eer_oracle", EER / "analyze.py")
    historical.ROOT = WORK
    from recipe.phimm.reward.asr_response import get_hyp_text

    records = []
    audits = {}
    all_terms = set()
    for model in ("v3", "A"):
        rows, audits[model] = read_decode(EER / (model + ".jsonl"), historical.DATASETS)
        metrics = json.loads((EER / (model + "-parents.compact.json")).read_text())
        events = json.loads((EER / (model + "-events.json")).read_text())
        by_recording = defaultdict(list)
        for event in events:
            by_recording[event["recording"]].append(event)
        segment_metrics = json.loads((EER / (model + "-segments.compact.json")).read_text())
        cursor = 0
        for (row, detail), metric in zip(rows, metrics, strict=True):
            raw_segments = [get_hyp_text(output) for output in detail["segment_outputs"]]
            count = len(raw_segments)
            segment_hypotheses = [item["RecoForMetrics"].split() for item in segment_metrics[cursor:cursor + count]]
            cursor += count
            extracted = {rule: [candidates(text, rule) for text in raw_segments] for rule in RULES}
            all_terms.update(term for rule in RULES for part in extracted[rule] for term in part)
            selected_events = by_recording[detail["extra_info"]["id"]]
            assert sum(event["error"] for event in selected_events) == row["eer_n_err"]
            assert len(selected_events) == row["eer_n_ref"]
            records.append(dict(dataset=model + "/" + row["asr_data_source"], id=detail["extra_info"]["id"],
                                reference=metric["TranscriptionForMetrics"].split(), hypotheses=segment_hypotheses,
                                extracted=extracted, events=selected_events, errors=row["eer_n_err"], denominator=row["eer_n_ref"], metric="EER"))
        assert cursor == len(segment_metrics)
    terms = sorted(all_terms)
    digest = hashlib.sha256(json.dumps(terms).encode()).hexdigest()[:16]
    normalized = historical.batch_score([("", term) for term in terms], "collector-terms-" + digest, EER / "pack")
    mapping = {term: tuple(item["RecoForMetrics"].split()) for term, item in zip(terms, normalized, strict=True)}
    dump(WORK / "eer-candidate-normalization.json", {key: list(value) for key, value in mapping.items()})
    return records, audits, mapping, historical.STOPWORDS


def prepare_openlong():
    sys.path.insert(0, str(LONG))
    from legacy_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
    from recipe.phimm.agentic.context_prompt import COMMON_WORDS, FILLER_WORD_KEYS
    from recipe.phimm.reward.asr_response import get_hyp_text

    normalizer = _HFEnglishTextNormalizer()
    stopwords = set(normalizer(" ".join(COMMON_WORDS)).split()) | set(FILLER_WORD_KEYS) | {"s", "t", "d", "ll", "m", "re", "ve"}
    with gzip.open(LONG / "aligned_legacy.pkl.gz", "rb") as stream:
        archived, cached = pickle.load(stream)
    records = []
    audits = {}
    mapping = {}
    for corpus in ("earnings21", "earnings22", "coraal"):
        rows, audits[corpus] = read_decode(LONG / (corpus + ".jsonl"))
        with gzip.open(SIDECARS / (corpus + "_refs.jsonl.gz"), "rt") as stream:
            sidecars = {row["parent_audio_path"]: row for row in map(json.loads, stream)}
        cache = {record["parent"]: record for record in cached[corpus]}
        for row, detail in rows:
            parent = detail["extra_info"]["parent_audio_path"]
            old = cache[parent]
            sidecar = sidecars[parent]
            assert sidecar["text"] == detail["reward_model"]["ground_truth"]
            assert sidecar["audio_path"] == [segment["audio_path"] for segment in detail["asr_segments"]]
            raw_segments = [get_hyp_text(output, version=2609) for output in detail["segment_outputs"]]
            prior_segments = [normalizer(get_hyp_text(output)).split() for output in detail["segment_outputs"]]
            hypotheses = [normalizer(text).split() for text in raw_segments]
            reference = old["ref"]
            reference_parts = [normalizer(text).split() for text in sidecar["segment_reference_texts"]]
            owners, reconciled = map_owners(reference, reference_parts)
            events = []
            ref_cursor = 0
            errors = Counter()
            for operation, ref_words, hyp_words in old["ali"]:
                if operation != "M":
                    errors[operation] += 1
                if operation in ("D", "S"):
                    events.append(dict(segment=owners[min(ref_cursor, len(owners) - 1)], reference_words=ref_words, operation=operation))
                ref_cursor += len(ref_words)
            assert sum(errors.values()) == old["counts"]["n_err"]
            assert len(reference) == old["counts"]["n_ref"]
            extracted = {rule: [candidates(text, rule) for text in raw_segments] for rule in RULES}
            for rule in RULES:
                for part in extracted[rule]:
                    for term in part:
                        if term not in mapping:
                            mapping[term] = tuple(normalizer(term).split())
            records.append(dict(dataset=corpus, id=parent, reference=reference, hypotheses=hypotheses, prior_hypotheses=prior_segments,
                                extracted=extracted, events=events, errors=sum(errors.values()), denominator=len(reference), metric="WER",
                                boundary_reconciled=reconciled))
    dump(WORK / "openlong-candidate-normalization.json", {key: list(value) for key, value in mapping.items()})
    return records, audits, mapping, stopwords


def simulate_record(record, mapping, stopwords):
    reference = record["reference"]
    hypotheses = record["hypotheses"]
    segment_count = len(hypotheses)
    events_by_segment = defaultdict(list)
    for event in record["events"]:
        if event["segment"] is not None:
            events_by_segment[event["segment"]].append(event)
    prior = set()
    past_by_segment = []
    for part in record.get("prior_hypotheses", hypotheses):
        past_by_segment.append(prior.copy())
        prior.update(part)
    if record["metric"] == "EER":
        oracle_strict = sum(event["error"] and event["supports"]["全部历史-oracle"] for event in record["events"])
        oracle_loose = sum(event["error"] and event["supports"]["全部历史-oracle-宽松"] for event in record["events"])
    else:
        oracle_strict = sum(bool((set(event["reference_words"]) - stopwords) & past_by_segment[event["segment"]]) for event in record["events"])
        oracle_loose = oracle_strict
    output = {}
    used_entries = defaultdict(set)
    examples = []
    for rule in RULES:
        extracted = record["extracted"][rule]
        total = sum(extracted, Counter())
        neighbours = variant_neighbours(total)
        lengths = {len(mapping[term]) for term in total if mapping[term]}
        reference_ngrams = {size: {tuple(reference[index:index + size]) for index in range(len(reference) - size + 1)} for size in lengths}
        correct = {term: bool(mapping[term]) and mapping[term] in reference_ngrams[len(mapping[term])] for term in total}
        positions = defaultdict(list)
        for segment, part in enumerate(extracted):
            for term in part:
                positions[term].append(segment)
        occurrence_cache = {}
        for mode in ("stream", "two_pass"):
            history = Counter()
            last_seen = {}
            for segment in range(segment_count):
                if mode == "stream":
                    counts = history
                    recency = last_seen
                else:
                    counts = total - extracted[segment]
                    recency = {term: positions[term][-1] if positions[term][-1] != segment else positions[term][-2] for term in counts}
                for minimum in (1, 2):
                    ranked = rank_table(counts, recency, neighbours, minimum)
                    for cap in CAPS:
                        table = ranked[:cap] if cap else ranked
                        key = f"{mode}/{rule}/min{minimum}/cap{cap or 999999}"
                        used_entries[key].update((term, correct[term]) for term in table)
                        counter = output.setdefault(key, Counter())
                        counter.update(prompts=1, entries=len(table), correct_entries=sum(correct[term] for term in table),
                                       wrong_entries=sum(not correct[term] for term in table), empty_prompts=int(not table))
                        counter["max_entries"] = max(counter["max_entries"], len(table))
                        wrong = [term for term in table if not correct[term]]
                        counter["wrong_prompt_exposures"] += len(wrong)
                        for term in wrong:
                            cache_key = (segment, term)
                            if cache_key not in occurrence_cache:
                                occurrence_cache[cache_key] = phrase_occurrences(hypotheses[segment], mapping[term])
                            counter["observed_wrong_copies"] += occurrence_cache[cache_key]
                        available_phrases = {mapping[term] for term in table if correct[term]}
                        available_words = {word for phrase in available_phrases for word in phrase}
                        for event in events_by_segment[segment]:
                            if record["metric"] == "EER":
                                if not event["error"]:
                                    continue
                                entity = tuple(event["reference"].split())
                                strict_hit = entity in available_phrases
                                loose_hit = bool((set(entity) - stopwords) & available_words)
                                counter["fixed_strict"] += strict_hit
                                counter["fixed_loose"] += loose_hit
                                counter["covered_strict"] += strict_hit and event["supports"]["全部历史-oracle"]
                                counter["covered_loose"] += loose_hit and event["supports"]["全部历史-oracle-宽松"]
                            else:
                                eligible = set(event["reference_words"]) - stopwords
                                hit = bool(eligible & available_words)
                                counter["fixed_strict"] += hit
                                counter["fixed_loose"] += hit
                                supported = bool(eligible & past_by_segment[segment])
                                counter["covered_strict"] += hit and supported
                                counter["covered_loose"] += hit and supported
                        if mode == "stream" and segment == segment_count - 1:
                            counter.update(final_entries=len(table), final_correct=sum(correct[term] for term in table))
                        if rule == "R3" and minimum == 2 and cap == 50 and len(examples) < 5 and wrong:
                            examples.append(dict(mode=mode, segment=segment, wrong=wrong[:5]))
                if mode == "stream":
                    history.update(extracted[segment])
                    last_seen.update({term: segment for term in extracted[segment]})
    for key, counter in output.items():
        counter.update(unique_entries=len(used_entries[key]), unique_correct=sum(correct for term, correct in used_entries[key]))
        counter.update(errors=record["errors"], denominator=record["denominator"], reference_words=len(reference),
                       oracle_strict=oracle_strict, oracle_loose=oracle_loose, recordings=1)
    return output, examples


def summarize(counter):
    result = dict(counter)
    for field in ("fixed_strict", "fixed_loose", "covered_strict", "covered_loose", "oracle_strict", "oracle_loose"):
        result.setdefault(field, 0)
    result["precision_pct"] = 100 * counter["correct_entries"] / counter["entries"] if counter["entries"] else None
    result["wrong_pct"] = 100 - result["precision_pct"] if result["precision_pct"] is not None else None
    result["unique_precision_pct"] = 100 * counter["unique_correct"] / counter["unique_entries"] if counter["unique_entries"] else None
    result["coverage_strict_pct"] = 100 * counter["covered_strict"] / counter["oracle_strict"] if counter["oracle_strict"] else None
    result["coverage_loose_pct"] = 100 * counter["covered_loose"] / counter["oracle_loose"] if counter["oracle_loose"] else None
    result["before"] = 100 * counter["errors"] / counter["denominator"] if counter["denominator"] else 0
    for scope in ("strict", "loose"):
        result["after_" + scope] = 100 * (counter["errors"] - counter["fixed_" + scope]) / counter["denominator"] if counter["denominator"] else 0
        result["gain_" + scope + "_pct"] = 100 * counter["fixed_" + scope] / counter["errors"] if counter["errors"] else 0
    result["wrong_exposure_per_1k"] = 1000 * counter["wrong_prompt_exposures"] / counter["reference_words"]
    result["observed_wrong_copies_per_1k"] = 1000 * counter["observed_wrong_copies"] / counter["reference_words"]
    result["mean_entries"] = counter["entries"] / counter["prompts"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("eer", "openlong"), required=True)
    arguments = parser.parse_args()
    started = time.time()
    records, audits, mapping, stopwords = prepare_eer() if arguments.suite == "eer" else prepare_openlong()
    totals = defaultdict(lambda: defaultdict(Counter))
    by_recording = []
    examples = []
    for index, record in enumerate(records):
        output, mistakes = simulate_record(record, mapping, stopwords)
        by_recording.append(dict(dataset=record["dataset"], id=record["id"], combinations={key: summarize(counter) for key, counter in output.items()}))
        for key, counter in output.items():
            previous_max = totals[record["dataset"]][key]["max_entries"]
            totals[record["dataset"]][key].update(counter)
            totals[record["dataset"]][key]["max_entries"] = max(previous_max, counter["max_entries"])
        if mistakes:
            examples.append(dict(dataset=record["dataset"], id=record["id"], examples=mistakes))
        if index % 10 == 0:
            print(arguments.suite, index, record["dataset"], round(time.time() - started, 1), flush=True)
    result = dict(suite=arguments.suite, audit=audits, stopwords=sorted(stopwords),
                  datasets={dataset: {key: summarize(counter) for key, counter in combinations.items()} for dataset, combinations in totals.items()},
                  examples=examples[:30], elapsed_seconds=time.time() - started, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  boundary_reconciled_recordings=sum(record.get("boundary_reconciled", False) for record in records))
    if arguments.suite == "eer":
        base = [result["datasets"]["v3/" + dataset]["stream/R1/min1/cap25"] for dataset in ("banking", "medical", "shiproom", "product", "meetings")]
        assert sum(item["oracle_strict"] for item in base) == 161
        assert sum(item["oracle_loose"] for item in base) == 283
        assert sum(item["errors"] for item in base) == 736
    dump(WORK / (arguments.suite + "-summary.json"), result)
    with gzip.open(WORK / (arguments.suite + "-recordings.json.gz"), "wt") as stream:
        json.dump(by_recording, stream, ensure_ascii=False)
    print("完成", arguments.suite, round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
