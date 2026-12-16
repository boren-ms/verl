import gzip
import importlib.util
import os
import pickle
from collections import Counter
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
