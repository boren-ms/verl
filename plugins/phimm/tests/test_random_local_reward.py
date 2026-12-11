"""CPU-only checks for Random-local scoring and per-segment ReMax credit assignment."""

import ast
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from recipe.phimm.agentic import scoring


@pytest.fixture
def local_config():
    return OmegaConf.create({"asr": {"reward_scope": "segment_local"}})


def group_row(references):
    return {
        "data_source": "earn_fy27",
        "reward_model": {
            "ground_truth": " ".join(references),
            "source_metadata_json": [
                json.dumps({"text": reference, "language": "English", "keywords": [reference]})
                for reference in references
            ],
        },
        "extra_info": {"language": "English"},
    }


@pytest.fixture
def word_scorer(monkeypatch):
    from jiwer import wer

    calls = []

    def score(config, row, responses, *, extra_info=None):
        calls.append((copy.deepcopy(row), list(responses), copy.deepcopy(extra_info)))
        accuracy = 1 - wer(row["reward_model"]["ground_truth"], " ".join(responses))
        baseline = (extra_info or {}).get("greedy_reward")
        return {"word": accuracy, "score": 0.0 if baseline is None else accuracy - baseline["word"]}

    monkeypatch.setattr(scoring, "score_response", score)
    return calls


def test_local_wer_prevents_cross_segment_compensation(local_config, word_scorer):
    row = group_row(["alpha", "beta"])
    responses = ["alpha beta", ""]
    joint = scoring.score_response({}, row, responses)
    local = scoring.score_training_group(local_config, row, responses)
    assert joint["word"] == 1.0
    assert local["word"] == 0.0
    assert [item["word"] for item in local["segment_scores"]] == [0.0, 0.0]
    assert word_scorer[-2][0]["reward_model"]["ground_truth"] == "alpha"
    assert word_scorer[-1][0]["reward_model"]["ground_truth"] == "beta"


def test_segment_scores_use_aligned_greedy_baselines(local_config, word_scorer):
    row = group_row(["one", "two three four"])
    before = copy.deepcopy(row)
    baseline = scoring.score_training_group(local_config, row, ["", "two three four"])
    info = {"greedy_reward": baseline, "greedy_hyp": "two three four"}
    result = scoring.score_training_group(local_config, row, ["one", "two three four"], extra_info=info)
    assert result["score"] == 0.5
    assert [item["score"] for item in result["segment_scores"]] == [1.0, 0.0]
    assert [call[2]["keywords"] for call in word_scorer[-2:]] == [["one"], ["two three four"]]
    assert row == before
    assert info["greedy_reward"] == baseline


def test_single_segment_is_identical(local_config, word_scorer):
    row = group_row(["one two"])
    responses = ["one"]
    assert (
        scoring.score_training_group(local_config, row, responses)["word"]
        == scoring.score_response({}, row, responses)["word"]
    )


@pytest.mark.parametrize("metadata", [None, [], [json.dumps({"ref": "wrong field"})]])
def test_missing_or_invalid_provenance_fails_closed(local_config, word_scorer, metadata):
    row = group_row(["one"])
    row["reward_model"]["source_metadata_json"] = metadata
    with pytest.raises(ValueError, match="reference"):
        scoring.score_training_group(local_config, row, ["one"])


def test_joint_default_dispatch_is_unchanged(word_scorer):
    row = group_row(["one", "two"])
    result = scoring.score_training_group({}, row, ["one", "two"])
    assert result == {"word": 1.0, "score": 0.0}
    assert len(word_scorer) == 1


@pytest.mark.parametrize("baseline", [{"score": 0}, {"segment_scores": []}])
def test_misaligned_baseline_fails_closed(local_config, word_scorer, baseline):
    with pytest.raises(ValueError, match="aligned"):
        scoring.score_training_group(local_config, group_row(["one"]), ["one"], extra_info={"greedy_reward": baseline})


def test_unknown_scope_fails_closed(word_scorer):
    with pytest.raises(ValueError, match="scope"):
        scoring.score_training_group({"asr": {"reward_scope": "invalid"}}, group_row(["one"]), ["one"])


def test_real_vote_scorer_keeps_local_greedy_delta_and_recipe_weights(local_config, monkeypatch):
    from recipe.phimm.reward import asr_measure, asr_metrics

    monkeypatch.setattr(asr_measure, "normalize_text", lambda text, **kwargs: text.lower().strip())
    monkeypatch.setattr(asr_metrics, "normalize_text", lambda text, **kwargs: text.lower().strip())
    monkeypatch.setattr(asr_measure, "compute_openml_acc", lambda *args, **kwargs: {})
    measures = {
        name: {"delta": "abs", "beta": beta, "vote": "delta", "clip": [-2, 2]}
        for name, beta in {"char": 1.0, "word": 1.0, "word_del": 0.2, "word_ins": 0.1, "word_kw": 0.2}.items()
    }
    measures.update({name: {"score": "acc", "beta": 0.05, "vote": "abs", "clip": [-2, 2]} for name in ("lang", "fmt")})
    local_config.rewards = {
        "earn_fy27": {
            "path": "recipe/phimm/reward/asr_vote.py",
            "name": "compute_score",
            "reward_kwargs": {"version": 2609, "reduce": {"mode": "average", "total": 2}, "measures": measures},
        }
    }
    row = group_row(["alpha", "beta gamma"])
    good = [f"<src=English><tgt=English>\n<verbatim>{text}</verbatim>" for text in ("alpha", "beta gamma")]
    bad = [good[0], "<src=English><tgt=English>\n<verbatim>beta</verbatim>"]
    baseline = scoring.score_training_group(local_config, row, bad)
    assert baseline["score"] == 0
    result = scoring.score_training_group(local_config, row, good, extra_info={"greedy_reward": baseline})
    unchanged = scoring.score_training_group(local_config, row, bad, extra_info={"greedy_reward": baseline})
    assert result["score"] > unchanged["score"]
    assert result["score"] == sum(item["score"] for item in result["segment_scores"]) / 2
    assert result["segment_scores"][0]["d_word"] == 0
    assert result["segment_scores"][1]["d_word"] == 0.5


def test_formatter_preserves_reference_provenance_without_changing_parent_fields():
    path = Path(scoring.__file__).parents[1] / "data/dataset.py"
    tree = ast.parse(path.read_text())
    methods = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"verl_format_ds", "_extra_info_value", "to_user_msg"}
    ]
    namespace = {"Path": Path, "pop_map_kwargs": lambda kwargs: {}}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    source = {
        "text": "alpha",
        "audio_path": "one.wav",
        "source_metadata_json": [json.dumps({"text": "alpha"})],
        "prompt": "task",
    }
    dataset = SimpleNamespace(column_names=list(source), map=lambda function, **kwargs: function(source))
    row = namespace["verl_format_ds"](dataset)
    assert row["reward_model"]["source_metadata_json"] == source["source_metadata_json"]
    assert row["reward_model"]["ground_truth"] == row["reward_model"]["gt_output"] == "alpha"
    assert row["prompt"] == [{"role": "user", "content": "task"}]


def agent_methods():
    path = Path(scoring.__file__).with_name("agent_loop.py")
    tree = ast.parse(path.read_text())
    agent = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ASRAgentLoop")
    methods = [
        node
        for node in agent.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name in {"run", "greedy_baseline"}
    ]
    namespace = {
        "asyncio": asyncio,
        "copy": copy,
        "json": json,
        "score_response": scoring.score_response,
        "score_training_group": scoring.score_training_group,
        "reward_scope": scoring.reward_scope,
        "segment_advantages": scoring.segment_advantages,
        "get_hyp_text": lambda texts, **kwargs: " ".join(texts),
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_agent_assigns_local_rewards_and_keeps_validation_joint(local_config, word_scorer):
    row = group_row(["alpha", "beta"])
    outputs = [
        SimpleNamespace(extra_fields={}, metrics=SimpleNamespace(generate_sequences=1.0)),
        SimpleNamespace(extra_fields={}, metrics=SimpleNamespace(generate_sequences=2.0)),
    ]
    texts = ["alpha", ""]

    async def generate_segments(rows, params, *, validate):
        return outputs, list(texts)

    agent = SimpleNamespace(
        config=local_config,
        generate_segments=generate_segments,
        tokenizer=SimpleNamespace(encode=lambda text, **kwargs: [1], eos_token_id=2),
    )
    local_config.data = {"version": 2609}
    methods = agent_methods()
    text, baseline = asyncio.run(methods["greedy_baseline"](agent, {**row, "asr_segments": [row, row]}))
    assert text == "alpha\n"
    assert [item["word"] for item in baseline["segment_scores"]] == [1.0, 0.0]
    texts[:] = ["", "beta"]
    info = {"greedy_reward": baseline}
    result = asyncio.run(methods["run"](agent, {}, asr_validate=False, asr_segments=[row, row], extra_info=info))
    assert result == outputs
    assert [output.reward_score for output in result] == [-1.0, 1.0]
    assert [output.extra_fields["reward_extra_info"]["asr_segment_advantage"] for output in result] == [-1.0, 1.0]
    assert [output.extra_fields["reward_extra_info"]["word"] for output in result] == [0.0, 1.0]
    assert all("segment_scores" not in output.extra_fields["reward_extra_info"] for output in result)
    assert [output.extra_fields["asr_segment_index"] for output in result] == [0, 1]
    assert all(output.extra_fields["asr_num_segments"] == 2 for output in result)
    texts[:] = ["alpha beta", ""]
    validated = asyncio.run(methods["run"](agent, {}, asr_validate=True, asr_segments=[row, row]))
    assert validated is outputs[0]
    assert validated.reward_score == 0.0
    assert validated.extra_fields["reward_extra_info"]["word"] == 1.0


def test_segment_advantages_subtract_greedy_segment_j():
    result = {"segment_scores": [{"score": 0.5}, {"score": 0.25}, {"score": 0.0}]}
    baseline = {"segment_scores": [{"score": 0.0}, {"score": 0.5}, {"score": 0.0}]}
    assert scoring.segment_advantages(result, baseline) == [0.5, -0.25, 0.0]
    assert scoring.segment_advantages(result, None) == [0.5, 0.25, 0.0]
    with pytest.raises(ValueError, match="aligned"):
        scoring.segment_advantages(result, {"segment_scores": [{"score": 0.0}]})


# ---------------------------------------------------------------------------
# Token span mapping: each segment is its own TransferQueue row
# ``{uid}_{session}_{j}`` holding [segment j prompt | segment j response]. The
# tests below run the real agent ``run``/``greedy_baseline`` methods, the real
# TransferQueue postprocess and ``AgentLoopOutput.as_dict`` reward placement,
# and the real ReMax estimator.
#
# Tokens outside every segment's response span get no advantage: chat template,
# audio and (when enabled) previous-context tokens are prompt tokens, outside
# response_mask; batch padding is masked. Segment boundaries are row
# boundaries, so there is no inter-segment marker token in any training row;
# the "\n" joining segment texts only exists in display/validation text. Each
# segment's generated stop/EOS token belongs to that segment's response and
# receives that segment's advantage, exactly as in Single.
# ---------------------------------------------------------------------------
EOS = 248046


def _tq_postprocess():
    import sys
    from unittest import mock

    sys.modules.setdefault("transfer_queue", mock.MagicMock())
    from verl.trainer.ppo.v1 import agent_loop_tq

    return agent_loop_tq


def segment_token_advantages(monkeypatch, config, references, sampled, greedy):
    """Return ReMax advantages, response masks and keys for one sampled session."""
    import torch

    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
    from verl.trainer.ppo.core_algos import compute_remax_outcome_advantage

    agent_loop_tq = _tq_postprocess()
    row = group_row(references)
    rows = [row] * len(references)
    texts = []
    lengths = iter(range(2, 100))

    def make_outputs(segment_texts):
        outputs = []
        for index, text in enumerate(segment_texts):
            response = [100 + index] * next(lengths) + [EOS]
            outputs.append(
                AgentLoopOutput(
                    prompt_ids=[7, 8, 9 + index],
                    response_ids=response,
                    response_mask=[1] * len(response),
                    metrics=AgentLoopMetrics(),
                    extra_fields={"text": text},
                )
            )
        return outputs

    async def generate_segments(segment_rows, params, *, validate):
        return make_outputs(texts), list(texts)

    agent = SimpleNamespace(config=config, generate_segments=generate_segments)
    methods = agent_methods()
    texts[:] = greedy
    _, baseline = asyncio.run(methods["greedy_baseline"](agent, {**row, "asr_segments": rows}))
    texts[:] = sampled
    info = {"greedy_reward": baseline}
    outputs = asyncio.run(methods["run"](agent, {}, asr_validate=False, asr_segments=rows, extra_info=info))
    outputs = outputs if isinstance(outputs, list) else [outputs]

    puts = []

    async def put(keys, fields, tags, partition_id):
        puts.append((keys, fields))

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put, raising=False)
    monkeypatch.setattr(agent_loop_tq, "list_of_dict_to_tensordict", lambda fields: fields)
    worker = SimpleNamespace(
        _compute_score=noop,
        _compute_teacher_logprobs=noop,
        _compute_multi_modal_inputs=lambda output, input_ids: None,
        _compute_position_ids=lambda ids, mask, mm: torch.arange(ids.size(1)).unsqueeze(0),
    )
    # Same rule as ASRWorker._run_prompt: local scope folds b_j into each row's reward.
    prompt_baseline = 0.0 if scoring.reward_scope(config) == "segment_local" else float(baseline["score"])
    kwargs = {"uid": "group", "session_id": 3, "global_steps": 1, "reward_baselines": torch.tensor(prompt_baseline)}
    asyncio.run(agent_loop_tq.AgentLoopWorkerTQBase._agent_loop_postprocess(worker, outputs, False, **kwargs))
    ((keys, fields),) = puts
    width = max(field["responses"].size(0) for field in fields) + 2  # trailing batch padding
    rewards = torch.zeros(len(fields), width)
    mask = torch.zeros(len(fields), width, dtype=torch.int64)
    for index, field in enumerate(fields):
        length = field["responses"].size(0)
        rewards[index, :length] = field["rm_scores"]
        mask[index, :length] = field["response_mask"]
        assert field["prompts"].tolist() == [7, 8, 9 + index]
        assert field["responses"][-1].item() == EOS
    baselines = torch.stack([field["reward_baselines"] for field in fields])
    advantages, _ = compute_remax_outcome_advantage(rewards, baselines, mask)
    return keys, advantages, mask, fields


def local_values(advantages, mask):
    values = []
    for row, row_mask in zip(advantages, mask, strict=True):
        span = row[row_mask.bool()]
        assert span.unique().numel() == 1
        assert (row[~row_mask.bool()] == 0).all()
        values.append(span[0].item())
    return values


def test_a_segment_tokens_receive_only_their_own_advantage(local_config, word_scorer, monkeypatch):
    keys, advantages, mask, fields = segment_token_advantages(
        monkeypatch,
        local_config,
        ["alpha", "beta", "gamma delta"],
        sampled=["alpha", "", "gamma delta"],
        greedy=["", "beta", "gamma"],
    )
    assert keys == ["group_3_0", "group_3_1", "group_3_2"]
    # r_j - b_j with the toy scorer: accuracy_j(sampled) - accuracy_j(greedy).
    assert local_values(advantages, mask) == [1.0, -1.0, 0.5]
    # Group-mean would have given every row 1/6; Random-local must not.
    assert len(set(local_values(advantages, mask))) == 3
    assert [field["extra_fields"]["asr_segment_index"] for field in fields] == [0, 1, 2]


def test_b_changing_one_segment_only_changes_that_segment(local_config, word_scorer, monkeypatch):
    refs, greedy = ["alpha", "beta", "gamma"], ["alpha", "", "gamma"]
    before, mask, _ = segment_token_advantages(monkeypatch, local_config, refs, ["alpha", "beta", "gamma"], greedy)[1:]
    after, _, _ = segment_token_advantages(monkeypatch, local_config, refs, ["alpha", "wrong", "gamma"], greedy)[1:]
    before, after = local_values(before, mask), local_values(after, mask)
    assert before[1] != after[1]
    assert before[0] == after[0] and before[2] == after[2]


def test_c_single_segment_tail_group_matches_single(word_scorer, monkeypatch):
    local = OmegaConf.create({"asr": {"reward_scope": "segment_local"}})
    joint = OmegaConf.create({"asr": {"reward_scope": "joint"}})
    for sampled, greedy in [(["alpha"], ["beta"]), (["beta"], ["alpha"]), (["alpha"], ["alpha"])]:
        local_result = segment_token_advantages(monkeypatch, local, ["alpha"], sampled, greedy)
        joint_result = segment_token_advantages(monkeypatch, joint, ["alpha"], sampled, greedy)
        assert local_result[0] == joint_result[0] == ["group_3_0"]
        assert torch_equal(local_result[1], joint_result[1])


def torch_equal(left, right):
    import torch

    return torch.equal(left, right)


def test_d_prompt_boundary_eos_and_padding_tokens(local_config, word_scorer, monkeypatch):
    _, advantages, mask, fields = segment_token_advantages(
        monkeypatch, local_config, ["alpha", "beta"], sampled=["alpha", ""], greedy=["", "beta"]
    )
    for index, field in enumerate(fields):
        length = field["responses"].size(0)
        # The segment's own EOS is part of its response span and gets r_j - b_j.
        assert advantages[index, length - 1].item() == [1.0, -1.0][index]
        # Batch padding beyond the response carries no advantage.
        assert (advantages[index, length:] == 0).all() and (mask[index, length:] == 0).all()
        # Prompt tokens (template/audio/context) are not in the advantage tensor at all.
        assert advantages.size(1) == max(f["responses"].size(0) for f in fields) + 2
    # No training row contains another segment's tokens or a boundary marker.
    assert {token for field in fields for token in field["responses"].tolist()} == {100, 101, EOS}
    assert all(set(field["responses"][:-1].tolist()) == {100 + index} for index, field in enumerate(fields))


def test_tq_postprocess_still_broadcasts_when_only_final_output_is_scored(monkeypatch):
    import torch

    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput

    agent_loop_tq = _tq_postprocess()
    outputs = [
        AgentLoopOutput(prompt_ids=[1], response_ids=[2, 3], response_mask=[1, 1], metrics=AgentLoopMetrics())
        for _ in range(2)
    ]
    outputs[-1].reward_score = 0.75
    outputs[-1].extra_fields = {"reward_extra_info": {"score": 0.75}}
    puts = []

    async def put(keys, fields, tags, partition_id):
        puts.append(fields)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put, raising=False)
    monkeypatch.setattr(agent_loop_tq, "list_of_dict_to_tensordict", lambda fields: fields)
    worker = SimpleNamespace(
        _compute_score=noop,
        _compute_teacher_logprobs=noop,
        _compute_multi_modal_inputs=lambda output, input_ids: None,
        _compute_position_ids=lambda ids, mask, mm: torch.arange(ids.size(1)).unsqueeze(0),
    )
    kwargs = {"uid": "u", "session_id": 0, "global_steps": 1}
    asyncio.run(agent_loop_tq.AgentLoopWorkerTQBase._agent_loop_postprocess(worker, outputs, False, **kwargs))
    (fields,) = puts
    assert [field["rm_scores"].tolist() for field in fields] == [[0.0, 0.75], [0.0, 0.75]]
    assert fields[0]["extra_fields"]["reward_extra_info"] == {"score": 0.75}


def test_config_has_only_reward_topology_and_output_changes():
    import recipe.phimm

    root = Path(recipe.phimm.__file__).parent / "config"
    verl = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root / "v2611_dev/earnings"), version_base=None):
        overrides = [f"hydra.searchpath=[file://{root},file://{verl}]"]
        reference = compose(config_name="prompt_ctx/remax_rm23_no_context", overrides=overrides)
        local = compose(config_name="prompt_ctx/remax_rm23_random_local", overrides=overrides)
    assert local.data.train_batch_size == local.data.gen_batch_size == 128
    assert local.actor_rollout_ref.actor.ppo_mini_batch_size == 128
    assert local.actor_rollout_ref.rollout.n == 8
    assert local.trainer.total_training_steps == 394
    assert local.trainer.nnodes == 1 and local.trainer.n_gpus_per_node == 8
    assert local.actor_rollout_ref.actor.use_dynamic_bsz
    assert local.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 2048
    assert local.asr.reward_scope == "segment_local"
    del local.asr.reward_scope
    local.trainer.nnodes = reference.trainer.nnodes
    local.trainer.experiment_name = reference.trainer.experiment_name
    assert OmegaConf.to_container(local, resolve=True) == OmegaConf.to_container(reference, resolve=True)
