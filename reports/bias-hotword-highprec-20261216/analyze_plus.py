"""远程单线程 R4+ 重放；参考仅用于事后计数，不进入候选选择。"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analyze import DATASETS, LABELS, OLD, ROOT, load, metric, save
from filters import count_ngrams

sys.path.insert(0, str(OLD))
VARIANTS = ("r4", "r4p1", "r4p2", "r4p3", "r6")


def main():
    import diagnose
    from tokenizers import Tokenizer

    from recipe.phimm.agentic import hotword_rules
    from recipe.phimm.agentic.context_prompt import BiasPrompt
    from recipe.phimm.agentic.hotword_rules import RuleSelector, extract, hotword, shown
    from recipe.phimm.reward import asr_inhouse_measure as measure
    from recipe.phimm.reward.asr_response import get_hyp_text

    original_extract = hotword_rules.extract

    def replay_extract(text, rule="r6"):
        """各变体共用同一候选包，避免反复POS；R4键与原快速分支一致。"""
        return original_extract(text, "r6")

    hotword_rules.extract = replay_extract

    tokenizer = Tokenizer.from_file("/tmp/dynamic-hotword-rules-v2-20261215/v3-tokenizer/tokenizer.json")

    def token_count(text):
        return len(tokenizer.encode(str(text), add_special_tokens=False).ids)

    rows, normalized = {}, {}
    for label in LABELS:
        rows[label], normalized[label] = {}, {}
        compact = load(f"{label}-segments.compact.json")
        cursor = 0
        for line in (OLD / f"{label}.jsonl").open():
            row = json.loads(line)
            if row["asr_data_source"] not in DATASETS:
                continue
            key = diagnose.identity(row)
            detail = json.loads(row["asr_detail"])
            count = len(detail["segment_outputs"])
            rows[label][key] = detail
            normalized[label][key] = [item["RecoForMetrics"].split() for item in compact[cursor : cursor + count]]
            cursor += count
        assert cursor == len(compact)
    events = load("B2-events.json.gz")
    by_segment = defaultdict(list)
    for event in events:
        by_segment[(event["dataset"], event["recording"], event["segment"])].append(event)
    mapping = load("normalization.json")
    extra_path = ROOT / "plus-normalization.json"
    if extra_path.exists():
        mapping.update(json.loads(extra_path.read_text()))
    missing = set()
    for label in ("A", "B2"):
        for record_number, (key, detail) in enumerate(rows[label].items()):
            for output in detail["segment_outputs"]:
                transcript = get_hyp_text(output)
                candidates = extract(transcript, "r6")["R6"]
                for term in candidates:
                    missing.update(form for form in hotword(term, shown(term, transcript)).forms if form not in mapping)
            if record_number % 25 == 0:
                print("准备规范化", label, record_number, len(missing), flush=True)
    if missing:
        diagnose.alignment.ROOT = ROOT
        pack = measure.ensure_pack_dir(Path("/tmp/eer-history-keyword-oracle-20261215/pack"))
        ordered = sorted(missing)
        scored = diagnose.alignment.batch_score([("", term) for term in ordered], "plus-terms", pack)
        extra = {term: value["RecoForMetrics"].strip() for term, value in zip(ordered, scored, strict=True)}
        mapping.update(extra)
        previous = json.loads(extra_path.read_text()) if extra_path.exists() else {}
        extra_path.write_text(json.dumps({**previous, **extra}, ensure_ascii=False))
    summary = json.loads((ROOT / "summary.json").read_text())
    stats, evidence, segment_rows = {}, [], []
    for label in ("A", "B2"):
        for rule in (*VARIANTS, *(rule + "+F3k2" for rule in VARIANTS if rule.startswith("r4p"))):
            stats[(label, rule)] = dict(
                covered=Counter(),
                covered_iii=Counter(),
                covered_ii=Counter(),
                wrong_ii=Counter(),
                wrong_ii_history=Counter(),
                kept_fixes=Counter(),
                removed_lures=Counter(),
                fitted_iii=0,
                fitted_covered=0,
                raw_terms=[],
                raw_tokens=[],
                full_tokens=[],
                fitted_terms=[],
                fitted_tokens=[],
                over4096=0,
                over1000=0,
                fitted_drops=0,
                all_history=Counter(),
            )
        for record_number, (key, detail) in enumerate(rows[label].items()):
            dataset, recording = key
            selectors = {rule: RuleSelector(rule, 1000) for rule in VARIANTS}
            record_events = [event for event in events if (event["dataset"], event["recording"]) == key]
            wanted = {event["reference"] for event in record_events}
            for source in ("A", "B2"):
                for output in rows[source][key]["segment_outputs"]:
                    transcript = get_hyp_text(output)
                    wanted.update(
                        mapping[form]
                        for term in extract(transcript, "r6")["R6"]
                        for form in hotword(term, shown(term, transcript)).forms
                        if form in mapping
                    )
            lengths = sorted({len(term.split()) for term in wanted if term})
            counts = {
                source: [count_ngrams(part, wanted, lengths) for part in normalized[source][key]] for source in LABELS
            }
            history = {source: Counter() for source in LABELS}
            wrong_history = defaultdict(set)
            seen_reference = set()
            base_prompt = "\n".join(item["content"] for item in detail["prompt"] if isinstance(item["content"], str))
            for segment, output in enumerate(detail["segment_outputs"]):
                tables = {rule: selector.entries() for rule, selector in selectors.items()}
                for rule in VARIANTS:
                    if rule.startswith("r4p"):
                        tables[rule + "+F3k2"] = tuple(
                            entry
                            for entry in tables[rule]
                            if max(
                                sum(bool(history[source][mapping[form]]) for source in LABELS) for form in entry.forms
                            )
                            >= 2
                        )
                current_events = by_segment[(dataset, recording, segment)]
                for rule, entries in tables.items():
                    state = stats[(label, rule)]
                    forms = {mapping[form] for entry in entries for form in entry.forms}
                    bias_prompt = BiasPrompt(entries)
                    fitted = BiasPrompt(entries[:1000], dropped=max(0, len(entries) - 1000)).fit(token_count, 4096)
                    fitted_forms = {mapping[form] for entry in fitted.entries for form in entry.forms}
                    raw_tokens = token_count(bias_prompt)
                    full_tokens = token_count(base_prompt + ("\n" + str(bias_prompt) if bias_prompt else ""))
                    state["raw_terms"].append(len(entries))
                    state["raw_tokens"].append(raw_tokens)
                    state["full_tokens"].append(full_tokens)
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
                            full_tokens=full_tokens,
                            dropped=fitted.dropped,
                        )
                    )
                    for event in current_events:
                        reference = event["reference"]
                        has_correct = reference in forms
                        if reference in seen_reference and history[label][reference]:
                            state["all_history"]["opportunities"] += 1
                            state["all_history"]["covered"] += has_correct
                        if event["A_error"] and event["prior_oracle"]:
                            state["covered"][dataset] += has_correct
                            state["covered_iii" if event["prior_generated"] else "covered_ii"][dataset] += has_correct
                            state["fitted_covered"] += reference in fitted_forms
                            if event["prior_generated"]:
                                state["fitted_iii"] += reference in fitted_forms
                            else:
                                wrong = event["A_hypothesis"] if label == "A" else event["B_hypothesis"]
                                state["wrong_ii"][dataset] += bool(wrong and wrong != reference and wrong in forms)
                                state["wrong_ii_history"][dataset] += bool(wrong_history[reference] & forms)
                            evidence.append(
                                dict(
                                    label=label,
                                    rule=rule,
                                    dataset=dataset,
                                    recording=recording,
                                    segment=segment,
                                    entity_index=event["entity_index"],
                                    reference=reference,
                                    prior_generated=event["prior_generated"],
                                    correct=has_correct,
                                    fitted=reference in fitted_forms,
                                )
                            )
                        if event["A_error"] and not event["B_error"] and event["strict"]:
                            state["kept_fixes"][dataset] += has_correct
                        if not event["A_error"] and event["B_error"] and event["lure"]:
                            state["removed_lures"][dataset] += event["B_hypothesis"] not in forms
                    if label == "B2" and rule == "r4":
                        actual = diagnose.entries(detail["previous_contexts"][segment])
                        assert [list(entry.forms) for entry in entries] == actual
                seen_reference.update(event["reference"] for event in current_events)
                for event in current_events:
                    wrong = event["A_hypothesis"] if label == "A" else event["B_hypothesis"]
                    is_error = event["A_error"] if label == "A" else event["B_error"]
                    if is_error and wrong and wrong != event["reference"]:
                        wrong_history[event["reference"]].add(wrong)
                for source in LABELS:
                    history[source].update(counts[source][segment])
                transcript = get_hyp_text(output)
                for selector in selectors.values():
                    selector.observe(transcript)
            print("重放", label, record_number, flush=True)
    output = []
    for (label, rule), state in stats.items():
        item = dict(label=label, rule=rule)
        for field in (
            "covered",
            "covered_iii",
            "covered_ii",
            "wrong_ii",
            "wrong_ii_history",
            "kept_fixes",
            "removed_lures",
        ):
            item[field] = sum(state[field].values())
            item[field + "_by"] = dict(state[field])
        for field in ("raw_terms", "raw_tokens", "full_tokens", "fitted_terms", "fitted_tokens"):
            item["mean_" + field] = sum(state[field]) / len(state[field])
            item["max_" + field] = max(state[field])
        for field in ("fitted_iii", "fitted_covered", "over4096", "over1000", "fitted_drops", "all_history"):
            item[field] = state[field]
        estimate_errors = {
            dataset: summary["baseline"]["errors"][dataset]
            - state["kept_fixes"][dataset]
            + sum(
                event["dataset"] == dataset and not event["A_error"] and event["B_error"] and event["lure"]
                for event in events
            )
            - state["removed_lures"][dataset]
            + summary["residual_by_dataset"][dataset]
            for dataset in DATASETS
        }
        item["estimate"] = metric(estimate_errors, summary["totals"])
        item["coverage_ceiling"] = metric(
            {dataset: summary["baseline"]["errors"][dataset] - state["covered"][dataset] for dataset in DATASETS},
            summary["totals"],
        )
        output.append(item)
    a_rows = {item["rule"]: item for item in output if item["label"] == "A"}
    assert a_rows["r4"]["covered_iii"] == 52
    assert a_rows["r6"]["covered_iii"] == 73
    save(
        "plus-summary.json",
        dict(
            rows=output,
            variants=list(VARIANTS),
            rule_code_sha256=__import__("hashlib")
            .sha256(Path(sys.modules[RuleSelector.__module__].__file__).read_bytes())
            .hexdigest(),
        ),
    )
    save("plus-events.json.gz", evidence)
    save("plus-segments.json.gz", segment_rows)
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
