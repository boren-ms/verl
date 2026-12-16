"""远程单CPU重放R4-W/R6-W；只在抽表后用参考审计覆盖。"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analyze import DATASETS, OLD, ROOT, load, metric, save
from word_coverage import coverage

sys.path.insert(0, str(OLD))
VARIANTS = ("r4w40", "r4w45", "r6w40", "r6w45")


def main():
    import diagnose
    from tokenizers import Tokenizer

    from recipe.phimm.agentic.context_prompt import BiasPrompt
    from recipe.phimm.agentic.hotword_rules import RuleSelector, extract, hotword, shown
    from recipe.phimm.reward import asr_inhouse_measure as measure
    from recipe.phimm.reward.asr_response import get_hyp_text

    tokenizer = Tokenizer.from_file("/tmp/dynamic-hotword-rules-v2-20261215/v3-tokenizer/tokenizer.json")

    def token_count(text):
        return len(tokenizer.encode(str(text), add_special_tokens=False).ids)

    rows = {}
    for label in ("A", "B2"):
        rows[label] = {}
        for line in (OLD / f"{label}.jsonl").open():
            row = json.loads(line)
            if row["asr_data_source"] in DATASETS:
                rows[label][diagnose.identity(row)] = json.loads(row["asr_detail"])
    events = load("B2-events.json.gz")
    by_segment = defaultdict(list)
    for event in events:
        by_segment[event["dataset"], event["recording"], event["segment"]].append(event)
    mapping = load("normalization.json")
    for filename in ("plus-normalization.json", "word-normalization.json"):
        if (ROOT / filename).exists():
            mapping.update(json.loads((ROOT / filename).read_text()))
    missing = set()
    for label, recordings in rows.items():
        for record_number, detail in enumerate(recordings.values()):
            for output in detail["segment_outputs"]:
                transcript = get_hyp_text(output)
                for rule in VARIANTS:
                    for term in extract(transcript, rule)[rule.upper()]:
                        missing.update(
                            form for form in hotword(term, shown(term, transcript)).forms if form not in mapping
                        )
            if record_number % 25 == 0:
                print("准备单词规范化", label, record_number, len(missing), flush=True)
    if missing:
        diagnose.alignment.ROOT = ROOT
        pack = measure.ensure_pack_dir(Path("/tmp/eer-history-keyword-oracle-20261215/pack"))
        ordered = sorted(missing)
        scored = diagnose.alignment.batch_score([("", term) for term in ordered], "word-terms", pack)
        extra = {term: value["RecoForMetrics"].strip() for term, value in zip(ordered, scored, strict=True)}
        mapping.update(extra)
        save("word-normalization.json", extra)
    base = json.loads((ROOT / "summary.json").read_text())
    lure_counts = Counter(
        event["dataset"] for event in events if not event["A_error"] and event["B_error"] and event["lure"]
    )
    stats, evidence, segment_rows = {}, [], []
    for label in rows:
        for rule in VARIANTS:
            stats[label, rule] = dict(
                covered=Counter(),
                covered_iii=Counter(),
                covered_ii=Counter(),
                relaxed=Counter(),
                relaxed_iii=Counter(),
                wrong_ii_history=Counter(),
                kept_fixes=Counter(),
                removed_lures=Counter(),
                fitted_iii=0,
                fitted_covered=0,
                over4096=0,
                over1000=0,
                fitted_drops=0,
                raw_terms=[],
                raw_tokens=[],
                full_tokens=[],
                fitted_terms=[],
                fitted_tokens=[],
            )
        for record_number, (key, detail) in enumerate(rows[label].items()):
            dataset, recording = key
            selectors = {rule: RuleSelector(rule, 1000) for rule in VARIANTS}
            wrong_history = defaultdict(set)
            base_prompt = "\n".join(item["content"] for item in detail["prompt"] if isinstance(item["content"], str))
            for segment, output in enumerate(detail["segment_outputs"]):
                current_events = by_segment[dataset, recording, segment]
                for rule, selector in selectors.items():
                    entries = selector.entries()
                    assert all(" " not in form and "-" not in form for entry in entries for form in entry.forms)
                    forms = {word for entry in entries for form in entry.forms for word in mapping[form].split()}
                    prompt = BiasPrompt(entries)
                    fitted = BiasPrompt(entries[:1000], dropped=max(0, len(entries) - 1000)).fit(token_count, 4096)
                    fitted_forms = {
                        word for entry in fitted.entries for form in entry.forms for word in mapping[form].split()
                    }
                    state = stats[label, rule]
                    raw_tokens = token_count(prompt)
                    state["raw_terms"].append(len(entries))
                    state["raw_tokens"].append(raw_tokens)
                    state["full_tokens"].append(token_count(base_prompt + ("\n" + str(prompt) if prompt else "")))
                    state["fitted_terms"].append(len(fitted.entries))
                    state["fitted_tokens"].append(token_count(fitted))
                    state["over4096"] += raw_tokens > 4096
                    state["over1000"] += len(entries) > 1000
                    state["fitted_drops"] += fitted.dropped
                    segment_rows.append(
                        dict(
                            label=label,
                            rule=rule,
                            dataset=dataset,
                            recording=recording,
                            segment=segment,
                            terms=len(entries),
                            tokens=raw_tokens,
                            dropped=fitted.dropped,
                        )
                    )
                    for event in current_events:
                        reference = event["reference"]
                        correct = coverage(reference, forms)
                        if event["A_error"] and event["prior_oracle"]:
                            state["covered"][dataset] += correct
                            state["covered_iii" if event["prior_generated"] else "covered_ii"][dataset] += correct
                            state["relaxed"][dataset] += coverage(reference, forms, relaxed=True)
                            if event["prior_generated"]:
                                state["relaxed_iii"][dataset] += coverage(reference, forms, relaxed=True)
                                state["fitted_iii"] += coverage(reference, fitted_forms)
                            else:
                                state["wrong_ii_history"][dataset] += any(
                                    coverage(wrong, forms) for wrong in wrong_history[reference]
                                )
                            state["fitted_covered"] += coverage(reference, fitted_forms)
                            evidence.append(
                                dict(
                                    label=label,
                                    rule=rule,
                                    dataset=dataset,
                                    recording=recording,
                                    segment=segment,
                                    entity_index=event["entity_index"],
                                    reference=reference,
                                    correct=correct,
                                    relaxed=coverage(reference, forms, relaxed=True),
                                    fitted=coverage(reference, fitted_forms),
                                )
                            )
                        if event["A_error"] and not event["B_error"] and event["strict"]:
                            state["kept_fixes"][dataset] += correct
                        if not event["A_error"] and event["B_error"] and event["lure"]:
                            state["removed_lures"][dataset] += not coverage(event["B_hypothesis"], forms)
                for event in current_events:
                    wrong = event["A_hypothesis"] if label == "A" else event["B_hypothesis"]
                    error = event["A_error"] if label == "A" else event["B_error"]
                    if error and wrong and wrong != event["reference"]:
                        wrong_history[event["reference"]].add(wrong)
                transcript = get_hyp_text(output)
                for selector in selectors.values():
                    selector.observe(transcript)
            print("单词重放", label, record_number, flush=True)
    output = []
    for (label, rule), state in stats.items():
        item = dict(label=label, rule=rule)
        for field in (
            "covered",
            "covered_iii",
            "covered_ii",
            "relaxed",
            "relaxed_iii",
            "wrong_ii_history",
            "kept_fixes",
            "removed_lures",
        ):
            item[field] = sum(state[field].values())
            item[field + "_by"] = dict(state[field])
        for field in ("raw_terms", "raw_tokens", "full_tokens", "fitted_terms", "fitted_tokens"):
            item["mean_" + field] = sum(state[field]) / len(state[field])
            item["max_" + field] = max(state[field])
        for field in ("fitted_iii", "fitted_covered", "over4096", "over1000", "fitted_drops"):
            item[field] = state[field]
        item["estimate"] = metric(
            {
                dataset: base["baseline"]["errors"][dataset]
                - state["kept_fixes"][dataset]
                + lure_counts[dataset]
                - state["removed_lures"][dataset]
                + base["residual_by_dataset"][dataset]
                for dataset in DATASETS
            },
            base["totals"],
        )
        item["coverage_ceiling"] = metric(
            {dataset: base["baseline"]["errors"][dataset] - state["covered"][dataset] for dataset in DATASETS},
            base["totals"],
        )
        output.append(item)
    save(
        "word-summary.json",
        dict(
            rows=output,
            variants=list(VARIANTS),
            rule_code_sha256=hashlib.sha256(
                Path(sys.modules[RuleSelector.__module__].__file__).read_bytes()
            ).hexdigest(),
        ),
    )
    save("word-events.json.gz", evidence)
    save("word-segments.json.gz", segment_rows)
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
