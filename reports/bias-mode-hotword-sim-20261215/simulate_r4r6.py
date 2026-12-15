"""CPU 上复用冻结计数，审计实际 bias 词块和完整 prompt 的预算。"""

import argparse
import copy
import gzip
import json
import multiprocessing
import pickle
import re
import time
import wave
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import bias_sim as previous
import blobfile as bf
from transformers import AutoTokenizer

from recipe.phimm.agentic.context_prompt import BiasPrompt
from recipe.phimm.agentic.hotword_rules import Hotword, RuleSelector, normalization_inputs, shown

ROOT = Path(__file__).resolve().parent
FROZEN = Path("/tmp/dynamic-hotword-rules-v2-20261215")
TOKENIZER = Path("/tmp/hotword-route-20261215/tokenizer")
HEADER_AUDIT = {}
WITNESSES = {}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_details(suite):
    paths = (
        [("v3", Path("/tmp/eer-history-keyword-oracle-20261215/v3.jsonl"))]
        if suite == "eer"
        else [
            (name, Path("/tmp/hotword-route-20261215") / (name + ".jsonl"))
            for name in ("earnings21", "earnings22", "coraal")
        ]
    )
    result = {}
    for label, path in paths:
        for line in path.open():
            row = json.loads(line)
            if suite == "eer" and row["asr_data_source"] not in {
                "medical",
                "banking",
                "product",
                "meetings",
                "shiproom",
            }:
                continue
            detail = json.loads(row["asr_detail"])
            identity = detail["extra_info"]["id" if suite == "eer" else "parent_audio_path"]
            result[label, identity] = detail
    return result


@lru_cache(maxsize=1024)
def wave_header(path):
    with bf.BlobFile(path, "rb", buffer_size=4096) as stream:
        with wave.open(stream, "rb") as audio:
            value = audio.getframerate(), audio.getnframes()
            HEADER_AUDIT[path] = {"sampling_rate": value[0], "frames": value[1]}
            return value


def render(tokenizer, detail, prompt):
    messages = copy.deepcopy(detail["prompt"])
    if prompt:
        next(message for message in reversed(messages) if message["role"] == "user")["content"] += "\n" + prompt
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def text_size(tokenizer, text):
    return sum(len(tokenizer(part).input_ids) for part in text.split("<audio>"))


def audio_budget(suite, detail, tokenizer):
    durations, embeds = [], []
    for segment, row in enumerate(detail["asr_segments"]):
        path = row["audio_path"]
        if isinstance(path, list):
            assert len(path) == 1
            path = path[0]
        if suite == "openlong":
            old_prompt = detail["previous_contexts"][segment]
            embeds.append(
                detail["context_audit"][segment]["prompt_tokens"]
                - text_size(tokenizer, render(tokenizer, detail, old_prompt))
            )
            match = re.search(r"#([0-9.]+):([0-9.]+)$", path)
            durations.append(float(match[2]) - float(match[1]) if match else 0)
        else:
            source, selector = path.rsplit("#", 1)
            start, end = map(float, selector.split(":"))
            rate, frames = wave_header(source)
            end_frame = min(int(end * rate), frames)
            samples = end_frame - int(start * rate)
            resampled = (samples * 16000 + rate - 1) // rate
            feature_frames = (resampled - 400) // 160 + 1
            embeds.append((feature_frames + 7) // 8)
            durations.append(samples / rate)
    assert all(value > 0 for value in embeds)
    return embeds, durations


def simulate(record, suite, detail, mapping, tokenizer, legacy):
    totals, maxima = {}, {}
    for name in ("B1", "B2-unprotected", "B2", "B3-unprotected", "B3"):
        totals[name] = Counter(
            errors=record["errors"],
            denominator=record["denominator"],
            recordings=1,
            reference_words=len(record["reference"]),
        )
        maxima[name] = Counter()
    selectors = {"B2": RuleSelector("r4", 1000), "B3": RuleSelector("r6", 1000)}
    state = legacy.ContextPrompt("bias", max_history=1000, max_terms=1000)
    reference = record["reference"]
    references, normalized = {}, {}
    previous_words = set()
    embeds, durations = audio_budget(suite, detail, tokenizer)
    events = defaultdict(list)
    for event in record["events"]:
        if event["segment"] is not None and (suite != "eer" or event["error"]):
            events[event["segment"]].append(event)

    def normalized_entry(entry):
        if entry not in normalized:
            forms = {mapping[form.lower()] for form in entry.forms} - {()}
            for form in forms:
                if len(form) not in references:
                    references[len(form)] = {
                        tuple(reference[index : index + len(form)]) for index in range(len(reference) - len(form) + 1)
                    }
            correct = {form for form in forms if form in references[len(form)]}
            display = mapping[entry.display.lower()]
            normalized[entry] = forms, correct, bool(display) and display in references[len(display)]
        return normalized[entry]

    for segment, transcript in enumerate(record["raw"]):

        @lru_cache(maxsize=256)
        def prompt_tokens(prompt):
            return len(tokenizer.encode(prompt, add_special_tokens=False))

        @lru_cache(maxsize=256)
        def full_text(prompt):
            return render(tokenizer, detail, prompt)

        @lru_cache(maxsize=256)
        def full_tokens(prompt, embedding=embeds[segment]):
            return text_size(tokenizer, full_text(prompt)) + embedding

        hypothesis_counts = {}
        prompts = {"B1": state.prompt}
        entries = {"B1": tuple(Hotword(term, term, (term,)) for term in state.terms)}
        dropped = {"B1": 0}
        for name, selector in selectors.items():
            all_entries = selector.entries()
            capped = all_entries[:1000]
            uncapped = BiasPrompt(capped, dropped=len(all_entries) - len(capped))
            prompts[name + "-unprotected"] = uncapped
            entries[name + "-unprotected"] = capped
            dropped[name + "-unprotected"] = len(all_entries) - len(capped)
            word_guarded = uncapped.fit(prompt_tokens, 4096)
            fitted = word_guarded.fit(full_tokens, 4096)
            prompts[name], entries[name], dropped[name] = fitted, fitted.entries, fitted.dropped
        for name, prompt in prompts.items():
            terms = entries[name]
            values = [normalized_entry(entry) for entry in terms]
            available = {form for forms, correct, display_correct in values for form in correct}
            words = {word for form in available for word in form}
            wrong = [forms for forms, correct, display_correct in values if not correct]
            copies = 0
            for forms in wrong:
                for form in forms:
                    if len(form) not in hypothesis_counts:
                        hypothesis = record["hypotheses"][segment]
                        hypothesis_counts[len(form)] = Counter(
                            tuple(hypothesis[index : index + len(form)])
                            for index in range(len(hypothesis) - len(form) + 1)
                        )
                copies += max((hypothesis_counts[len(form)][form] for form in forms), default=0)
            tokens = prompt_tokens(prompt)
            full = full_tokens(prompt)
            counts = totals[name]
            counts.update(
                prompts=1,
                entries=len(terms),
                correct_entries=len(terms) - len(wrong),
                wrong_entries=len(wrong),
                wrong_prompt_exposures=len(wrong),
                display_correct_entries=sum(value[2] for value in values),
                observed_wrong_copies=copies,
                prompts_over_4096=int(tokens > 4096),
                full_over_4096=int(full > 4096),
                terms_dropped=dropped[name],
            )
            counts["budget_pruned_prompts"] += name in selectors and len(terms) < len(entries[name + "-unprotected"])
            counts["audio_seconds"] += durations[segment]
            counts["full_tokens_sum"] += full
            maxima[name]["max_tokens"] = max(maxima[name]["max_tokens"], tokens)
            maxima[name]["max_full_tokens"] = max(maxima[name]["max_full_tokens"], full)
            maxima[name]["max_entries"] = max(maxima[name]["max_entries"], len(terms))
            for kind, size in (("word_block", tokens), ("full_prompt", full)):
                identity = record["dataset"] + "/" + name + "/" + kind
                if size > WITNESSES.get(identity, {}).get("tokens", -1):
                    WITNESSES[identity] = {
                        "tokens": size,
                        "recording": record["id"],
                        "segment": segment,
                        "entries": len(terms),
                        "audio_embed_tokens": embeds[segment],
                        "prompt": str(prompt),
                        "full_text": full_text(prompt),
                    }
            for event in events[segment]:
                if suite == "eer":
                    entity = tuple(event["reference"].split())
                    strict = entity in available
                    loose = bool((set(entity) - STOPWORDS) & words)
                    oracle = event["supports"]["全部历史-oracle"]
                    oracle_loose = event["supports"]["全部历史-oracle-宽松"]
                    counts["generated_covered"] += strict and event["supports"]["全部历史-generated"]
                else:
                    eligible = set(event["reference_words"]) - STOPWORDS
                    strict = bool(eligible & words)
                    loose = strict
                    oracle = oracle_loose = bool(eligible & previous_words)
                counts["fixed_strict"] += strict
                counts["fixed_loose"] += loose
                counts["oracle_strict"] += oracle
                counts["oracle_loose"] += oracle_loose
                counts["covered_strict"] += strict and oracle
                counts["covered_loose"] += loose and oracle_loose
        state.observe(transcript)
        for selector in selectors.values():
            selector.observe(transcript)
        previous_words.update(record.get("prior_hypotheses", record["hypotheses"])[segment])
    return totals, maxima


def simulate_job(record):
    global WITNESSES
    WITNESSES = {}
    label = record["dataset"].split("/")[0]
    values, peaks = simulate(record, SIM_SUITE, DETAILS[label, record["id"]], MAPPING, TOKENIZER_MODEL, LEGACY)
    return values, peaks, WITNESSES, HEADER_AUDIT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("eer", "openlong"), required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    legacy = previous.load_context(ROOT / "context_prompt_snapshot.py")
    with gzip.open(FROZEN / (args.suite + "-prepared.pkl.gz"), "rb") as stream:
        records, old_mapping, STOPWORDS = pickle.load(stream)
    records = [record for record in records if args.suite != "eer" or record["dataset"].startswith("v3/")]
    details = load_details(args.suite)
    displays = set()
    for record in records:
        for text, frozen in zip(record["raw"], record["extracted"]["R6"], strict=True):
            displays.update(
                term.lower()
                for term in legacy._bias_terms(text, legacy.COMMON_WORD_KEYS | legacy.FILLER_WORD_KEYS, True)
            )
            for term in frozen:
                displays.add(shown(term, text).lower())
                displays.update(alias.lower() for alias in normalization_inputs(term))
    mapping = previous.normalize_displays(args.suite, displays)
    dump(ROOT / (args.suite + "-r4r6-normalization.json"), mapping)
    print("规范化完成", args.suite, len(displays), round(time.time() - started, 1), flush=True)
    totals = defaultdict(lambda: defaultdict(Counter))
    maxima = defaultdict(lambda: defaultdict(Counter))
    segments = defaultdict(lambda: Counter(recordings=0, segments=0, max_segments=0))
    SIM_SUITE, DETAILS, MAPPING, TOKENIZER_MODEL, LEGACY = args.suite, details, mapping, tokenizer, legacy
    pool = multiprocessing.get_context("fork").Pool(args.jobs) if args.jobs > 1 else None
    jobs = pool.imap(simulate_job, records) if pool else map(simulate_job, records)
    combined_witnesses = {}
    for index, (record, (values, peaks, witnesses, headers)) in enumerate(zip(records, jobs, strict=True)):
        HEADER_AUDIT.update(headers)
        for identity, witness in witnesses.items():
            if witness["tokens"] > combined_witnesses.get(identity, {}).get("tokens", -1):
                combined_witnesses[identity] = witness
        for scope in (record["dataset"], "v3" if args.suite == "eer" else "OpenLong"):
            segments[scope]["recordings"] += 1
            segments[scope]["segments"] += len(record["raw"])
            segments[scope]["max_segments"] = max(segments[scope]["max_segments"], len(record["raw"]))
            for name in values:
                totals[scope][name].update(values[name])
                for field, value in peaks[name].items():
                    maxima[scope][name][field] = max(maxima[scope][name][field], value)
        if index % 5 == 0:
            print("模拟", args.suite, index, len(records), round(time.time() - started, 1), flush=True)
        result = {
            scope: {
                name: {**previous.base.summarize(counts), **maxima[scope][name]} for name, counts in settings.items()
            }
            for scope, settings in totals.items()
        }
        dump(
            ROOT / (args.suite + "-r4r6-progress.json"),
            {"finished": index + 1, "total": len(records), "elapsed_seconds": time.time() - started},
        )
        dump(
            ROOT / (args.suite + "-r4r6-summary.json"),
            {"datasets": result, "segments": dict(segments), "elapsed_seconds": time.time() - started},
        )
    dump(ROOT / (args.suite + "-wave-header-audit.json"), HEADER_AUDIT)
    if pool:
        pool.close()
        pool.join()
    with gzip.open(ROOT / (args.suite + "-r4r6-maxima.json.gz"), "wt") as stream:
        json.dump(combined_witnesses, stream, ensure_ascii=False)
