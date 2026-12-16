import gzip
import importlib.util
import json
import os
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.phimm.agentic.context_prompt import BiasPrompt, ContextPrompt
from recipe.phimm.agentic.hotword_rules import Hotword, RuleSelector, extract, normalization_inputs


def test_r4_normalization_and_recency():
    selector = RuleSelector("r4", 2)
    selector.observe("Dr. Schlegel's, Project-based work costs twenty five. Zeta Alpha Zeta.")
    entries = selector.entries()
    keys = [entry.key for entry in entries]
    assert keys.index("zeta") < keys.index("alpha")
    assert {"twenty five", "project-based", "dr schlegel's"} <= set(keys)
    forms = {form for entry in entries for form in entry.forms}
    assert {"doctor schlegel", "project based"} <= forms
    selector.observe("")
    assert selector.entries()
    selector.observe("")
    assert selector.entries() == ()


def test_r4_does_not_require_pos_or_wordnet(monkeypatch):
    import recipe.phimm.agentic.hotword_rules as rules

    monkeypatch.setattr(rules.nltk, "pos_tag", lambda *args: pytest.fail("R4 must not call POS"))
    assert extract("unique R4 example 12345", "r4")["R4"]["12345"] == 1


@pytest.mark.parametrize("selector", ["legacy", "unknown"])
def test_invalid_selector(selector):
    with pytest.raises(ValueError, match="bias_selector"):
        ContextPrompt("bias", bias_selector=selector)


@pytest.mark.parametrize("selector", ["r4p1", "r4p2", "r4p3", "r4w40", "r4w45", "r6w40", "r6w45"])
def test_r4plus_selector_configuration(selector):
    context = ContextPrompt("bias", bias_selector=selector)
    assert context.selector.rule == selector


def test_r6w_is_exact_r6w40_alias():
    current, frozen = RuleSelector("r6w", 2), RuleSelector("r6w40", 2)
    for transcript in ("Dr. Schlegel's iron lung. Bank of America patients.", "A diagnosis of infection.", "", ""):
        assert current.entries() == frozen.entries()
        current.observe(transcript)
        frozen.observe(transcript)
    assert current.entries() == frozen.entries() == ()
    assert ContextPrompt("bias", bias_selector="r6w").selector.rule == "r6w40"


@pytest.mark.parametrize("rule", ["r4", "r6"])
def test_default_prompt_bytes_unchanged(rule):
    from recipe.phimm.agentic.context_prompt import append_context

    context = ContextPrompt("bias", bias_selector=rule, max_history=1000, max_terms=1000)
    context.observe("Dr. Schlegel's iron lung. Bank of America patients.")
    previous = f"Pay extra attention to the following phrases/words: {context.context}."
    messages = [{"role": "user", "content": "Transcribe the audio clip into text.<audio>\nThe language is English."}]
    assert str(context.prompt).encode() == previous.encode()
    expected = messages[0]["content"] + "\n" + previous
    assert append_context(messages, context.prompt)[0]["content"].encode() == expected.encode()
    assert append_context(messages, context.prompt, "verl")[0]["content"].encode() == expected.encode()


def test_moe_prompt_fit_preserves_format_and_drop_count():
    entries = tuple(Hotword(str(index), str(index), ("x" * 1000,)) for index in range(8))
    prompt = BiasPrompt(entries, dropped=3, bias_format="moe")
    fitted = prompt.fit(len, 4096).drop_oldest()
    assert fitted.bias_format == "moe"
    assert fitted.dropped == 8
    assert fitted.startswith("Pay extra attention to the following phrases: ")
    assert "phrases/words" not in fitted


@pytest.mark.parametrize("label", ["A", "B2"])
def test_frozen_r6w_all_segments_and_historical_coverage(label):
    root = Path(os.environ.get("HOTWORD_R6W_FROZEN_ROOT", "/nonexistent"))
    evidence = root / "bias-hotword-highprec-20261216"
    source = root / "bias-hotword-diagnosis-20261216"
    if not (evidence / "word-summary.json").exists():
        pytest.skip("Set HOTWORD_R6W_FROZEN_ROOT to frozen A/B2 and word-level evidence directories")
    from tokenizers import Tokenizer

    from recipe.phimm.agentic.hotword_rules import COMMON, FILLERS
    from recipe.phimm.reward.asr_response import get_hyp_text

    tokenizer = Tokenizer.from_file(str(root / "dynamic-hotword-rules-v2-20261215/v3-tokenizer/tokenizer.json"))
    adapter = SimpleNamespace(encode=lambda text, **kwargs: tokenizer.encode(str(text), **kwargs).ids)
    mapping = json.loads((source / "normalization.json").read_text())
    for filename in ("plus-normalization.json", "word-normalization.json"):
        mapping.update(json.loads((evidence / filename).read_text()))
    with gzip.open(source / "B2-events.json.gz", "rt") as stream:
        events = defaultdict(list)
        for event in json.load(stream):
            if event["A_error"] and event["prior_oracle"]:
                events[event["dataset"], event["recording"], event["segment"]].append(event)
    with gzip.open(evidence / "word-segments.json.gz", "rt") as stream:
        frozen_segments = {
            (row["dataset"], row["recording"], row["segment"]): row
            for row in json.load(stream)
            if row["label"] == label and row["rule"] == "r6w40"
        }
    expected = next(
        row
        for row in json.loads((evidence / "word-summary.json").read_text())["rows"]
        if row["label"] == label and row["rule"] == "r6w40"
    )
    counts = Counter()
    lengths = defaultdict(list)
    for line in (source / f"{label}.jsonl").open():
        row = json.loads(line)
        if row["asr_data_source"] not in {"banking", "medical", "shiproom", "product", "meetings"}:
            continue
        detail = json.loads(row["asr_detail"])
        recording = str(detail["extra_info"]["id"])
        context = ContextPrompt("bias", bias_selector="r6w", max_history=1000, max_terms=1000, tokenizer=adapter)
        legacy = RuleSelector("r6w40", 1000)
        for segment, output in enumerate(detail["segment_outputs"]):
            key = row["asr_data_source"], recording, segment
            entries = context.selector.entries()
            assert entries == legacy.entries(), key
            frozen = frozen_segments[key]
            assert len(entries) == frozen["terms"], key
            assert len(adapter.encode(BiasPrompt(entries), add_special_tokens=False)) == frozen["tokens"], key
            assert context.prompt.dropped == frozen["dropped"], key
            forms = {word for entry in context.entries for form in entry.forms for word in mapping[form].split()}
            for event in events[key]:
                words = set(event["reference"].split())
                if len(event["reference"].split()) > 1:
                    words = {
                        word for word in words if word not in COMMON | FILLERS and re.search(r"[a-z]", word)
                    } or words
                covered = bool(words) and words <= forms
                counts["fitted_covered"] += covered
                counts["fitted_iii"] += covered and event["prior_generated"]
            counts["segments"] += 1
            lengths["raw_terms"].append(len(entries))
            lengths["fitted_terms"].append(len(context.entries))
            lengths["fitted_tokens"].append(len(adapter.encode(context.prompt, add_special_tokens=False)))
            transcript = get_hyp_text(output)
            context.observe(transcript)
            legacy.observe(transcript)
    assert counts["segments"] == 3889
    assert counts["fitted_iii"] == expected["fitted_iii"] == (73 if label == "A" else 69)
    assert counts["fitted_covered"] == expected["fitted_covered"] == (76 if label == "A" else 73)
    for name, values in lengths.items():
        assert sum(values) / len(values) == pytest.approx(expected[f"mean_{name}"])
        assert max(values) == expected[f"max_{name}"]


def test_bias_limits_keep_newest_and_count_drops():
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
    context = ContextPrompt("bias", max_history=1000, max_terms=1, tokenizer=tokenizer)
    context.observe("OpenAI. NVIDIA.")
    assert context.terms == ("NVIDIA",)
    assert context.prompt.dropped > 0
    context.max_terms = -1
    context.prefix = "x" * 4090
    context.observe("Microsoft.")
    assert context.prompt == ""
    assert context.terms_dropped >= 3


def test_bias_prompt_fit_includes_aliases_and_prefix():
    entries = tuple(Hotword(str(index), str(index), ("x" * 1000,)) for index in range(8))
    prompt = BiasPrompt(entries, "prefix", 3)
    fitted = prompt.fit(len, 4096)
    assert fitted.entries == entries[:4]
    assert fitted.dropped == 7
    assert str(fitted).startswith("prefix *")
    assert len(fitted) <= 4096


@pytest.mark.parametrize(("rule", "expected"), [("r4", 54), ("r6", 75)])
def test_frozen_eer_v3_segment_parity(rule, expected):
    root = Path(os.environ.get("HOTWORD_FROZEN_ROOT", "/nonexistent"))
    if not (root / "eer-prepared.pkl.gz").exists():
        pytest.skip("Set HOTWORD_FROZEN_ROOT to the frozen ropefish CPU simulation directory")
    specification = importlib.util.spec_from_file_location("frozen_collector", root / "collector.py")
    frozen = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(frozen)
    with gzip.open(root / "eer-prepared.pkl.gz", "rb") as stream:
        records, mapping, _ = pickle.load(stream)
    covered = 0
    for record in records:
        if not record["dataset"].startswith("v3/"):
            continue
        selector = RuleSelector(rule, 1000)
        history, active, recency = Counter(), Counter(), {}
        neighbours = frozen.variant_neighbours(sum(record["extracted"]["R2"], Counter()))
        for segment, transcript in enumerate(record["raw"]):
            entries = selector.entries()
            expected_keys = set(frozen.rank_table(history, recency, neighbours, 1)) | (set(active) - set(history))
            assert {entry.key for entry in entries} == expected_keys, (record["id"], segment, rule)
            forms = {mapping[alias] for key in expected_keys for alias in normalization_inputs(key) if mapping[alias]}
            for event in record["events"]:
                if event["segment"] == segment and event["error"] and event["supports"]["全部历史-oracle"]:
                    covered += tuple(event["reference"].split()) in forms
            extracted = extract(transcript, rule)
            assert extracted["R2"] == record["extracted"]["R2"][segment]
            assert extracted[rule.upper()] == record["extracted"][rule.upper()][segment]
            selector.observe(transcript)
            history.update(extracted["R2"])
            active.update(extracted[rule.upper()])
            recency.update({term: segment for term in extracted["R2"]})
    assert covered == expected
