"""Counterfactual per-segment reward (segcf): d_i = R(greedy with segment i sampled) - R(greedy)."""

import asyncio

import pytest
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401, F811

from recipe.phimm.agentic.scoring import _compute_reward_metrics
from recipe.phimm.agentic.segment_cf import cf_beta, cf_single_segment, counterfactual_scores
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


def response(text, language="English"):
    return f"<src={language}><tgt={language}>\n<verbatim>{text}</verbatim>"


KWARGS = REWARD["reward_kwargs"]
REFERENCE = "alpha bridge gamma delta epsilon zeta eta theta iota kappa"
GREEDY = [response("alpha bridge gamma delta epsilon"), response("zeta eta theta iota kappa")]


def scorer(greedy, reference=REFERENCE):
    """The trajectory scorer bound to the fixed raw greedy measurements, as in training."""
    baseline = compute_score(greedy, reference, extra_info={}, **KWARGS)
    assert baseline["score"] == 0.0  # baseline-collection sentinel, never used as R(greedy)
    info = {"greedy_reward": baseline}
    return lambda texts: float(compute_score(texts, reference, extra_info=info, **KWARGS)["score"])


def d_values(sampled, greedy=GREEDY, reference=REFERENCE):
    return counterfactual_scores(scorer(greedy, reference), sampled, greedy)


# ---------------------------------------------------------------- definition


def test_single_segment_d_equals_rescored_remax_advantage():
    greedy = [response("alpha bridge gamma delta")]
    sampled = [response("alpha bridge gamma")]
    score = scorer(greedy, "alpha bridge gamma delta")
    result = counterfactual_scores(score, sampled, greedy)
    r, rg = score(sampled), score(greedy)
    # K=1: d_1 is the ReMax advantage of the sampled trajectory against the rescored greedy.
    assert result["d"] == [pytest.approx(r - rg)]
    assert result["gap"] == pytest.approx(r - rg)
    assert result["interaction"] == pytest.approx(0.0, abs=1e-12)
    # R(greedy) is its rescored value (absolute lang/fmt terms), not the sentinel 0.
    assert rg == pytest.approx(0.05)


def test_greedy_chain_has_zero_d():
    result = d_values(list(GREEDY))
    assert result["d"] == [0.0, 0.0]
    assert result["gap"] == 0.0 and result["interaction"] == 0.0


def test_reuses_given_reward_without_changing_d():
    sampled = [response("alpha bridge gamma delta"), GREEDY[1]]
    computed = d_values(sampled)
    reused = counterfactual_scores(scorer(GREEDY), sampled, GREEDY, reward=computed["R"])
    assert reused["d"] == computed["d"] and reused["gap"] == computed["gap"]


def test_rejects_mismatched_segment_counts():
    with pytest.raises(ValueError, match="equal K>=1"):
        d_values([GREEDY[0]])
    with pytest.raises(ValueError, match="equal K>=1"):
        counterfactual_scores(lambda texts: 0.0, [], [])


# ---------------------------------------------------------------- perturbations


@pytest.mark.parametrize("index", [0, 1])
def test_whole_segment_omission_is_penalized(index):
    sampled = list(GREEDY)
    sampled[index] = response("")
    result = d_values(sampled)
    assert result["d"][index] < 0
    assert result["d"][1 - index] == 0.0


@pytest.mark.parametrize("n", [1, 2, 3])
def test_cut_deletion_is_penalized(n):
    left = "alpha bridge gamma delta epsilon".split()
    right = "zeta eta theta iota kappa".split()
    end_deleted = d_values([response(" ".join(left[:-n])), GREEDY[1]])
    start_deleted = d_values([GREEDY[0], response(" ".join(right[n:]))])
    assert end_deleted["d"][0] < 0 and end_deleted["d"][1] == 0.0
    assert start_deleted["d"][1] < 0 and start_deleted["d"][0] == 0.0


def test_cross_segment_repetition_is_penalized():
    result = d_values([GREEDY[0], response("delta epsilon zeta eta theta iota kappa")])
    assert result["d"][1] < 0


def test_cut_word_move_is_recorded_not_required_neutral(record_property):
    # The whole text is unchanged, so R(sampled) = R(greedy), but each single-segment
    # replacement creates a deletion or a repetition. Offline mean d was -0.024.
    sampled = [response("alpha bridge gamma delta"), response("epsilon zeta eta theta iota kappa")]
    result = d_values(sampled)
    assert result["gap"] == 0.0
    assert result["interaction"] == pytest.approx(-result["sum_d"])
    record_property("segcf_move_d", result["d"])
    # Reproduce the offline reference example (segcf-offline d3ee7e385) exactly.
    ref = "alpha bridge gamma delta"
    greedy = [response("alpha bridge"), response("gamma delta")]
    moved = counterfactual_scores(scorer(greedy, ref), [response("alpha"), response("bridge gamma delta")], greedy)
    assert moved["gap"] == 0.0
    assert moved["d"] == [pytest.approx(-0.292857, abs=1e-6), pytest.approx(-0.280357, abs=1e-6)]


# ---------------------------------------------------------------- config


def test_config_defaults_to_disabled():
    assert cf_beta(OmegaConf.create({})) == 0.0
    assert cf_beta(OmegaConf.create({"asr": {"segment_cf": {"beta": 0.5}}})) == 0.0
    assert cf_beta(OmegaConf.create({"asr": {"segment_cf": {"enable": True}}})) == 0.5
    assert not cf_single_segment(OmegaConf.create({"asr": {"segment_cf": {"enable": True}}}))
    with pytest.raises(ValueError):
        cf_beta(OmegaConf.create({"asr": {"segment_cf": {"enable": True, "beta": float("nan")}}}))


def test_seconds_metrics_report_the_step_total():
    metrics = _compute_reward_metrics({"segcf_extra_seconds": [0.5, 1.5, None], "segcf_d": [0.1, -0.1]})
    assert metrics["reward-aux/segcf_extra_seconds/sum"] == 2.0
    assert metrics["reward-core/segcf_extra_seconds/mean"] == 1.0
    assert "reward-aux/segcf_d/sum" not in metrics


# ---------------------------------------------------------------- agent loop


@pytest.fixture
def cf_loop(multi_turn_loop):  # noqa: F811
    loop, rows, _ = multi_turn_loop
    loop.rollout_config.prompt_length = 512
    for row in rows:
        # No aligner metadata: segcf needs only the parent reference.
        row["data_source"] = "earnings_sc23"
        row["extra_info"] = {}
    loop.config = OmegaConf.merge(
        loop.config,
        {"rewards": {"train_librispeech": REWARD}, "reward_map": {"earnings_sc23": "train_librispeech"}},
    )
    hyps = {900: response("the cat sat"), 902: response("on a mat")}
    calls = {"n": 0}

    def decode(tokens, **kwargs):
        calls["n"] += 1
        # The first two decodes belong to the greedy baseline: it gets segment 2 right.
        if calls["n"] <= 2 and tokens[0] == 902:
            return response("on the mat")
        return hyps[tokens[0]]

    loop.tokenizer.decode = decode
    loop.reset_decode = lambda: calls.update(n=0)
    return loop, rows


def run_training(loop, rows, asr, reference="the cat sat on the mat"):
    loop.reset_decode()
    loop.config.asr = asr
    sample = {**rows[0], "asr_segments": rows, "reward_model": {"ground_truth": reference}}
    _, greedy = asyncio.run(loop.greedy_baseline(sample))
    outputs = asyncio.run(
        loop.run(
            {"logprobs": True},
            asr_validate=False,
            asr_segments=rows,
            reward_model={"ground_truth": reference},
            extra_info={**rows[0]["extra_info"], "greedy_reward": greedy},
        )
    )
    return greedy, outputs


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_each_segment_gets_shared_reward_plus_beta_d(cf_loop, beta):
    loop, rows = cf_loop
    greedy_off, shared = run_training(loop, rows, {})
    assert "segcf_greedy_texts" not in greedy_off
    greedy, outputs = run_training(loop, rows, {"segment_cf": {"enable": True, "beta": beta}})
    assert greedy["segcf_greedy_texts"] == [response("the cat sat"), response("on the mat")]
    first, second = (o.extra_fields["reward_extra_info"] for o in outputs)
    R = shared[0].reward_score
    assert first["score"] == second["score"] == R
    # Segment 1 equals greedy; segment 2 ("on a mat") is worse than greedy ("on the mat").
    assert first["segcf_d"] == 0.0
    assert second["segcf_d"] < 0
    assert second["segcf_d"] == pytest.approx(R - first["segcf_R_greedy"])
    for output, extra in zip(outputs, (first, second), strict=True):
        assert output.reward_score == pytest.approx(R + beta * extra["segcf_d"])
        assert extra["segcf_reward"] == output.reward_score
        # The ReMax baseline is unchanged: no per-output override.
        assert "reward_baseline_override" not in output.extra_fields
    assert first["segcf_K"] == 2 and "segcf_K" not in second
    assert first["segcf_interaction"] == pytest.approx(0.0, abs=1e-12)
    assert first["segcf_extra_seconds"] >= 0


def test_single_segment_rows_keep_shared_reward_unless_enabled(cf_loop):
    loop, rows = cf_loop
    single = [rows[1]]
    asr = {"segment_cf": {"enable": True, "beta": 0.5}}
    _, output = run_training(loop, single, asr, reference="on the mat")
    assert output.reward_score == output.extra_fields["reward_extra_info"]["score"]
    assert "segcf_d" not in output.extra_fields["reward_extra_info"]
    _, output = run_training(loop, single, {"segment_cf": {**asr["segment_cf"], "single_segment": True}}, "on the mat")
    extra = output.extra_fields["reward_extra_info"]
    assert extra["segcf_d"] == pytest.approx(extra["score"] - extra["segcf_R_greedy"])
    assert output.reward_score == pytest.approx(extra["score"] + 0.5 * extra["segcf_d"])


def test_segment_cf_and_segment_credit_are_exclusive(cf_loop):
    loop, rows = cf_loop
    asr = {"segment_cf": {"enable": True}, "segment_credit": {"enable": True, "beta": 0.5}}
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_training(loop, rows, asr)


def test_missing_greedy_segments_fail_loudly(cf_loop):
    loop, rows = cf_loop
    # A baseline collected without segcf has measurements but no greedy segment responses.
    greedy, _ = run_training(loop, rows, {})
    loop.config.asr = {"segment_cf": {"enable": True}}
    with pytest.raises(ValueError, match="greedy baseline's raw segment responses"):
        asyncio.run(
            loop.run(
                {"logprobs": True},
                asr_validate=False,
                asr_segments=rows,
                reward_model={"ground_truth": "the cat sat on the mat"},
                extra_info={"greedy_reward": greedy},
            )
        )


@pytest.mark.parametrize("segcf", [False, True])
def test_no_context_keeps_empty_history_and_shared_reward(cf_loop, segcf):
    loop, rows = cf_loop
    asr = {"context_aware": {"enable": False, "mode": "text", "max_history": 2}}
    if segcf:
        asr["segment_cf"] = {"enable": True, "beta": 0.5}
    _, outputs = run_training(loop, rows, asr)
    assert len(outputs) == 2
    texts = [text[0] for text, _ in loop.processor.calls]
    assert len(texts) == 4  # greedy and sampled, K=2 each
    assert all(o.extra_fields["asr_previous_context"] == "" for o in outputs)
    # Without context every user turn is the bare task: nothing is appended after the audio marker.
    assert all("<|im_start|>user\ntask<audio><|im_end|>" in text for text in texts)
    scores = [o.extra_fields["reward_extra_info"]["score"] for o in outputs]
    assert scores[0] == scores[1]  # K segments still share one R
    if not segcf:
        assert outputs[0].reward_score == outputs[1].reward_score == scores[0]


@pytest.mark.parametrize("count", [1, 2, 6, 10])
@pytest.mark.parametrize("enabled", [False, True])
def test_port_matches_frozen_sc4_agent_loop(agent_loop, count, enabled):  # noqa: F811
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
        cf_beta=cf_beta,
        cf_single_segment=cf_single_segment,
        counterfactual_scores=counterfactual_scores,
        credit_beta=lambda config: 0.0,
        credit_reward=lambda config: "shared",
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(frozen), "exec"), namespace)
    greedy = [response(f"alpha word{i}") for i in range(count)]
    sampled = [response(f"alpha {'error' if i % 2 else 'word' + str(i)}") for i in range(count)]
    reference = " ".join(f"alpha word{i}" for i in range(count))
    config = OmegaConf.create(
        {
            "data": {"version": 2609},
            "asr": {"segment_cf": {"enable": enabled, "beta": 0.5, "single_segment": False}},
            "rewards": {"train_librispeech": REWARD},
            "reward_map": {"test": "train_librispeech"},
        }
    )
    rows = [{"audio_path": f"a.wav#{i}:{i + 1}", "data_source": "test", "extra_info": {}} for i in range(count)]

    async def evaluate(legacy):
        loop = agent_loop["ASRAgentLoop"]()
        loop.config = copy.deepcopy(config)
        if legacy:
            for name in ("greedy_baseline", "_counterfactual", "run"):
                setattr(loop, name, MethodType(namespace[name], loop))
            # sc4's separate alignment-based credit branch is disabled in this experiment.
            loop._segment_measures = lambda *args: None
            loop._junction_measures = lambda *args: None

        async def generate(rows, params, **kwargs):
            outputs = [
                SimpleNamespace(
                    response_ids=[i],
                    extra_fields={"asr_previous_context": ""},
                    metrics=SimpleNamespace(generate_sequences=1.0),
                )
                for i in range(count)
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
            details.append((output.reward_score, extra, output.response_ids))
        return text, baseline, details

    assert asyncio.run(evaluate(False)) == asyncio.run(evaluate(True))


@pytest.mark.parametrize("enabled", [False, True])
def test_segment_rewards_and_chain_metrics_survive_real_tq_postprocess(cf_loop, monkeypatch, enabled):
    """Follow ASR scores through real TQ serialization, mocking only the queue write."""
    import torch

    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
    from verl.trainer.ppo.v1 import agent_loop_tq

    loop, rows = cf_loop
    asr = {"segment_cf": {"enable": enabled, "beta": 0.5}}
    _, sampled = run_training(loop, rows, asr)
    expected_rewards = [out.reward_score for out in sampled]
    outputs = [AgentLoopOutput(**{**vars(out), "metrics": vars(out.metrics)}) for out in sampled]
    worker = agent_loop_tq.AgentLoopWorkerTQBase.__new__(agent_loop_tq.AgentLoopWorkerTQBase)
    worker.reward_loop_worker_handles = None
    worker.distillation_enabled = False
    worker._compute_multi_modal_inputs = lambda output, input_ids: {}
    worker._compute_position_ids = lambda input_ids, *args: torch.arange(input_ids.shape[-1]).unsqueeze(0)
    captured = {}

    async def put(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(agent_loop_tq, "async_kv_batch_put_verified", put)
    asyncio.run(worker._agent_loop_postprocess(outputs, False, uid="parent", session_id=0, global_steps=1))
    assert captured["keys"] == ["parent_0_0", "parent_0_1"]
    assert captured["partition_id"] == "train"
    fields = captured["fields"]
    rewards = [float(fields["rm_scores"][i][-1]) for i in range(2)]
    assert rewards == pytest.approx(expected_rewards)
    extras = list(fields["extra_fields"])
    first, second = [record["reward_extra_info"] for record in extras]
    if enabled:
        assert rewards[0] != rewards[1]
        assert first["segcf_d"] == 0 and second["segcf_d"] < 0
        for key in (
            "segcf_K",
            "segcf_R_greedy",
            "segcf_gap",
            "segcf_sum_d",
            "segcf_interaction",
            "segcf_extra_seconds",
        ):
            assert first[key] == outputs[0].extra_fields["reward_extra_info"][key]
            assert key not in second
        assert first["segcf_K"] == 2
        metrics = _compute_reward_metrics(
            {"segcf_K": [first["segcf_K"]], "segcf_extra_seconds": [first["segcf_extra_seconds"]]}
        )
        assert metrics["reward-core/segcf_K/mean"] == 2
        assert metrics["reward-aux/segcf_extra_seconds/sum"] == first["segcf_extra_seconds"]
    else:
        assert rewards[0] == rewards[1]
        assert "segcf_d" not in first and "segcf_K" not in first
