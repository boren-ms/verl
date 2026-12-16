"""CPU coverage of whole-parent counterfactual rewards and the agent-loop contract."""

import asyncio
import json
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401

from recipe.phimm.agentic.scoring import _compute_reward_metrics
from recipe.phimm.agentic.segment_cf import cf_beta, counterfactual_scores
from recipe.phimm.reward.asr_vote import compute_score

REWARD = {
    "path": "recipe/phimm/reward/asr_vote.py",
    "name": "compute_score",
    "reward_kwargs": {
        "version": 2609,
        "text_norm": "identity",
        "reduce": {"mode": "average", "total": 2},
        "measures": {
            "char": {"delta": "abs", "beta": 1.0, "vote": "delta", "clip": [-2, 2]},
            "word": {"delta": "abs", "beta": 1.0, "vote": "delta", "clip": [-2, 2]},
            "word_del": {"delta": "abs", "beta": 0.2, "vote": "delta", "clip": [-2, 2]},
            "word_ins": {"delta": "abs", "beta": 0.1, "vote": "delta", "clip": [-2, 2]},
            "word_kw": {"delta": "abs", "beta": 0.2, "vote": "delta", "clip": [-2, 2]},
            "lang": {"score": "acc", "beta": 0.05, "vote": "abs", "clip": [-2, 2]},
            "fmt": {"score": "acc", "beta": 0.05, "vote": "abs", "clip": [-2, 2]},
        },
    },
}


def response(text):
    return f"<src=English><tgt=English>\n<verbatim>{text}</verbatim>"


def options(beta=0.5):
    return {"segment_cf": {"enable": True, "beta": beta}}


@pytest.mark.parametrize("count", [2, 3])
def test_deltas_match_hand_calculation_and_preserve_order(count):
    greedy = ["a", "b", "c"][:count]
    sampled = [text.upper() for text in greedy]
    calls = []

    def score(texts):
        calls.append(texts)
        return sum((index + 1) * (text.isupper()) for index, text in enumerate(texts)) + 7

    result = counterfactual_scores(score, sampled, greedy)
    assert result["d"] == list(range(1, count + 1))
    assert result["sum_d"] == result["gap"] == count * (count + 1) / 2
    assert result["interaction"] == 0
    assert result["score_calls"] == len(calls) == count + 2
    assert calls[:2] == [sampled, greedy]
    assert greedy == ["a", "b", "c"][:count]


def test_real_vote_scorer_rescores_greedy_instead_of_sentinel():
    greedy = [response("alpha bridge"), response("gamma delta")]
    sampled = [response("alpha"), response("bridge gamma delta")]
    reference = "alpha bridge gamma delta"
    baseline = compute_score(greedy, reference, **REWARD["reward_kwargs"])
    assert baseline["score"] == 0

    def score(texts):
        return compute_score(texts, reference, extra_info={"greedy_reward": baseline}, **REWARD["reward_kwargs"])[
            "score"
        ]

    result = counterfactual_scores(score, sampled, greedy, reward=score(sampled))
    assert result["R_greedy"] == pytest.approx(0.05)
    assert result["gap"] == 0
    expected = [(-2 / 7 - 1 / 4 - 0.2 / 4) / 2, (-2 / 7 - 1 / 4 - 0.1 / 4) / 2]
    assert result["d"] == pytest.approx(expected)
    assert result["interaction"] == pytest.approx(-sum(expected))
    assert result["score_calls"] == 3


@pytest.mark.parametrize("sampled,greedy", [([], []), (["a"], ["a", "b"]), (["a", "b"], ["a"])])
def test_bad_segment_counts_fail_before_scoring(sampled, greedy):
    score = Mock()
    with pytest.raises(ValueError, match="equal K>=1"):
        counterfactual_scores(score, sampled, greedy)
    score.assert_not_called()


@pytest.mark.parametrize("greedy", ["ab", None, [None, "b"]])
def test_bad_greedy_responses(greedy):
    with pytest.raises(ValueError, match="segment lists|string segment"):
        counterfactual_scores(Mock(), ["a", "b"], greedy)


@pytest.mark.parametrize("beta", [-1, float("nan"), float("inf")])
def test_invalid_beta(beta):
    with pytest.raises(ValueError, match="finite non-negative"):
        cf_beta({"asr": options(beta), "algorithm": {"adv_estimator": "remax"}})


def test_mode_validation_and_legacy_conflict():
    assert cf_beta({}) is None
    assert cf_beta({"asr": {"segment_cf": {"enable": False, "beta": -1}}}) is None
    with pytest.raises(ValueError, match="K=1 must"):
        cf_beta({"asr": {"segment_cf": {"enable": True, "single_segment": True}}})
    with pytest.raises(ValueError, match="mutually exclusive"):
        cf_beta({"asr": {"segment_cf": {"enable": True}, "segment_credit": {"enable": True}}})
    with pytest.raises(ValueError, match="requires algorithm"):
        cf_beta({"asr": options(), "algorithm": {"adv_estimator": "grpo"}})


@pytest.fixture
def cf_loop(multi_turn_loop):  # noqa: F811
    loop, rows, _ = multi_turn_loop
    loop.rollout_config.prompt_length = 512
    loop.config = OmegaConf.merge(
        loop.config,
        {"rewards": {"test": REWARD}, "algorithm": {"adv_estimator": "remax"}},
    )
    calls = {"count": 0}

    def decode(tokens, **kwargs):
        calls["count"] += 1
        if tokens[0] == 900:
            return response("the cat sat")
        return response("on the mat" if calls["count"] <= 2 else "on a mat")

    loop.tokenizer.decode = decode
    loop.reset_decode = lambda: calls.update(count=0)
    return loop, rows


def run_training(loop, rows, asr):
    loop.reset_decode()
    loop.config.asr = asr
    reference = {"ground_truth": "the cat sat on the mat"}
    _, greedy = asyncio.run(loop.greedy_baseline({**rows[0], "asr_segments": rows, "reward_model": reference}))
    outputs = asyncio.run(
        loop.run(
            {"logprobs": True},
            asr_validate=False,
            asr_segments=rows,
            reward_model=reference,
            extra_info={"greedy_reward": greedy},
        )
    )
    return greedy, outputs


@pytest.mark.parametrize("beta", [0, 0.5, 1])
def test_per_segment_reward_and_diagnostics(cf_loop, beta):
    loop, rows = cf_loop
    baseline_off, shared = run_training(loop, rows, {})
    assert "segcf_greedy_texts" not in baseline_off
    baseline, outputs = run_training(loop, rows, options(beta))
    assert baseline["score"] == baseline_off["score"] == 0
    assert len(baseline["segcf_greedy_texts"]) == 2
    first, second = [output.extra_fields["reward_extra_info"] for output in outputs]
    assert first["segcf_d"] == 0
    assert second["segcf_d"] < 0
    for output, extra in zip(outputs, [first, second], strict=True):
        assert output.reward_score == pytest.approx(shared[0].reward_score + beta * extra["segcf_d"])
        assert output.reward_score == extra["segcf_reward"]
        assert "reward_baseline_override" not in output.extra_fields
    assert first["segcf_extra_score_calls"] == 3
    assert first["segcf_extra_seconds"] >= 0
    assert first["segcf_interaction"] == pytest.approx(0)
    assert "segcf_extra_seconds" not in second


def test_single_segment_is_unchanged(cf_loop):
    loop, rows = cf_loop
    baseline_off, shared = run_training(loop, rows[:1], {})
    baseline, output = run_training(loop, rows[:1], options())
    assert baseline == baseline_off
    assert output.reward_score == shared.reward_score
    assert output.extra_fields == shared.extra_fields


def test_disabled_mode_preserves_all_rewards_and_metrics(cf_loop):
    loop, rows = cf_loop
    old_baseline, shared = run_training(loop, rows, {})
    baseline, outputs = run_training(loop, rows, {"segment_cf": {"enable": False, "beta": 0.5}})
    assert baseline == old_baseline
    for output, old in zip(outputs, shared, strict=True):
        assert output.reward_score == old.reward_score
        assert output.extra_fields == old.extra_fields
        extra, old_extra = output.extra_fields["reward_extra_info"], old.extra_fields["reward_extra_info"]
        assert _compute_reward_metrics({key: [value] for key, value in extra.items()}) == _compute_reward_metrics(
            {key: [value] for key, value in old_extra.items()}
        )


@pytest.mark.parametrize("greedy_texts", [None, ["one segment"]])
def test_missing_or_mismatched_greedy_segments(cf_loop, greedy_texts):
    loop, rows = cf_loop
    baseline, _ = run_training(loop, rows, {})
    if greedy_texts is not None:
        baseline["segcf_greedy_texts"] = greedy_texts
    loop.config.asr = options()
    with pytest.raises(ValueError, match="raw segment responses|equal K>=1"):
        asyncio.run(
            loop.run({"logprobs": True}, asr_validate=False, asr_segments=rows, extra_info={"greedy_reward": baseline})
        )


def test_validation_never_applies_counterfactual_credit(cf_loop):
    loop, rows = cf_loop
    loop.config.asr = options()
    output = asyncio.run(loop.run({}, asr_validate=True, asr_segments=rows))
    assert output.reward_score == output.extra_fields["reward_extra_info"]["score"]
    assert not any(key.startswith("segcf") for key in output.extra_fields["reward_extra_info"])


def test_metrics_record_population_variance_and_step_cost():
    metrics = _compute_reward_metrics(
        {"segcf_d": [-0.5, 0.5], "segcf_extra_seconds": [1, 2], "segcf_extra_score_calls": [3, 4], "old_seconds": [5]}
    )
    assert metrics["reward-core/segcf_d/mean"] == 0
    assert metrics["reward-aux/segcf_d/var"] == 0.25
    assert metrics["reward-aux/segcf_extra_seconds/sum"] == 3
    assert metrics["reward-aux/segcf_extra_score_calls/sum"] == 7
    assert "reward-aux/old_seconds/sum" not in metrics


@pytest.mark.parametrize("count", [1, 2, 6, 10])
@pytest.mark.parametrize("enabled", [False, True])
def test_port_matches_frozen_sc4_rewards_and_diagnostics(agent_loop, count, enabled):  # noqa: F811
    """Compare real scorer/rewards and baseline integration to the frozen sc4 methods."""
    import ast
    import copy
    import hashlib
    from pathlib import Path
    from types import MethodType, SimpleNamespace

    frozen = Path(__file__).with_name("fixtures") / "segcf_c0718b9d1_agent_loop.txt"
    raw = frozen.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "133a237907a97c22af67cdf4fc76dbfeaf8935a8dd1f9bacfb17bb28c5c8326c"
    cls = next(node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef) and node.name == "ASRAgentLoop")
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name in {"greedy_baseline", "_counterfactual", "run"}
    ]
    namespace = dict(agent_loop["ASRAgentLoop"].run.__globals__)
    namespace.update(
        cf_beta=lambda config: (
            config["asr"]["segment_cf"].get("beta", 0.5) if config["asr"]["segment_cf"].get("enable") else 0.0
        ),
        cf_single_segment=lambda config: False,
        counterfactual_scores=counterfactual_scores,
        credit_beta=lambda config: 0.0,
        credit_reward=lambda config: "shared",
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(frozen), "exec"), namespace)
    greedy = [response(f"alpha word{index}") for index in range(count)]
    sampled = [response(f"alpha {'error' if index % 2 else 'word' + str(index)}") for index in range(count)]
    reference = " ".join(f"alpha word{index}" for index in range(count))
    config = OmegaConf.create(
        {
            "data": {"version": 2609},
            "algorithm": {"adv_estimator": "remax"},
            "asr": {"segment_cf": {"enable": enabled, "beta": 0.5, "single_segment": False}},
            "rewards": {"train_librispeech": REWARD},
            "reward_map": {"test": "train_librispeech"},
        }
    )
    rows = [
        {"audio_path": f"a.wav#{index}:{index + 1}", "data_source": "test", "extra_info": {}} for index in range(count)
    ]

    async def evaluate(legacy):
        loop = agent_loop["ASRAgentLoop"]()
        loop.config = copy.deepcopy(config)
        if legacy:
            for name in ("greedy_baseline", "_counterfactual", "run"):
                setattr(loop, name, MethodType(namespace[name], loop))
            loop._segment_measures = lambda *args: None
            loop._junction_measures = lambda *args: None

        async def generate(rows, params, **kwargs):
            outputs = [
                SimpleNamespace(
                    response_ids=[index],
                    extra_fields={"asr_previous_context": ""},
                    metrics=SimpleNamespace(generate_sequences=1.0),
                )
                for index in range(count)
            ]
            return outputs, list(greedy if params.get("temperature") == 0 else sampled)

        loop.generate_segments = generate
        parent = {**rows[0], "asr_segments": rows, "reward_model": {"ground_truth": reference}}
        text, baseline = await loop.greedy_baseline(parent)
        result = await loop.run(
            {},
            asr_validate=False,
            asr_segments=rows,
            reward_model={"ground_truth": reference},
            extra_info={"greedy_reward": baseline},
        )
        outputs = result if isinstance(result, list) else [result]
        details = []
        for output in outputs:
            extra = dict(output.extra_fields["reward_extra_info"])
            extra.pop("segcf_extra_seconds", None)
            extra.pop("segcf_extra_score_calls", None)
            if count == 1:
                detail = json.loads(extra["asr_detail"])
                detail["extra_info"]["greedy_reward"].pop("segcf_greedy_texts", None)
                extra["asr_detail"] = json.dumps(detail, ensure_ascii=False)
            details.append((output.reward_score, extra, output.response_ids))
        if count == 1:
            baseline.pop("segcf_greedy_texts", None)
        return text, baseline, details

    assert asyncio.run(evaluate(False)) == asyncio.run(evaluate(True))
