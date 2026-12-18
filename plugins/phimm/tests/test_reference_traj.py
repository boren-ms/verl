"""LUFFY-style reference trajectories: injection, advantage cap, exclusion rules and config checks."""

import asyncio
import json
import warnings
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401

from recipe.phimm.agentic.reference_traj import (
    clip_advantage,
    exclusion_reasons,
    load_exclusion_list,
    luffy_reward_metrics,
    reference_response,
    reference_row_mask,
    reference_token_metrics,
    split_reward_infos,
    validate_reference_config,
)

STANDARD = "<src=English><tgt=English>\n<VERBATIM>\n"
PERFECT = {"char": 1.0, "word": 1.0, "word_del": 1.0, "word_ins": 1.0, "word_kw": 1.0}


def test_reference_response_keeps_greedy_header_verbatim():
    response, header, issues = reference_response(STANDARD + "hello world", "Hello, world.", "English")
    assert (response, header, issues) == (STANDARD + "Hello, world.", STANDARD, [])

    repeated = "<src=English><tgt=English>\n" + STANDARD
    response, header, issues = reference_response(repeated + "hi", "Hi.", "English")
    assert response == repeated + "Hi." and header == repeated
    assert issues == ["repeated_language_header"]


@pytest.mark.parametrize(
    ("reference", "greedy_word", "cleaned", "header_issues", "reference_scores", "expected"),
    [
        ("a b c d", 0.5, "a b", [], PERFECT, []),
        ("a b c d", 0.5, "a b", ["repeated_language_header"], PERFECT, ["header"]),
        ("a b c d", 0.5, "a b", [], {**PERFECT, "char": 0.99}, ["lexical"]),
        (".", 1.0, "x", [], {**PERFECT, "word": 0.0}, ["lexical", "no_lexical"]),
        # WER >= 1 alone is not enough; the cleaned hypothesis must also be at least twice as long.
        ("a b", 0.0, "x y z", [], PERFECT, []),
        ("a b", 0.0, "w x y z", [], PERFECT, ["wer_hyp_ratio"]),
        # An empty reference uses max(n_ref, 1) for both WER and the length ratio.
        ("", 0.0, "x y", [], PERFECT, ["no_lexical", "wer_hyp_ratio"]),
        # Float measures recover integer error counts: 1 - 0.9 is WER 0.1, not 0.0999...
        ("a b c d e f g h i j", 0.9, "a", [], PERFECT, []),
    ],
)
def test_exclusion_reasons_follow_the_precheck_rules(
    reference, greedy_word, cleaned, header_issues, reference_scores, expected
):
    assert exclusion_reasons(reference, {"word": greedy_word}, cleaned, header_issues, reference_scores) == expected


@pytest.mark.parametrize(
    ("raw", "cap", "clamp", "expected"),
    [
        (0.2, 0.5, True, (0.2, False, False)),
        (0.9, 0.5, True, (0.5, True, False)),
        (0.5, 0.5, True, (0.5, False, False)),
        (-0.3, 0.5, True, (0.0, False, True)),
        (-0.3, 0.5, False, (-0.3, False, False)),
        (0.9, None, True, (0.9, False, False)),
    ],
)
def test_clip_advantage_caps_above_and_zeroes_negatives(raw, cap, clamp, expected):
    assert clip_advantage(raw, cap, clamp) == expected


def test_exclusion_list_keys_and_duplicates(tmp_path):
    rows = [{"data_source": "earnings_org", "id": "a"}, {"data_source": "quartr", "id": 7}]
    path = tmp_path / "list.json"
    path.write_text(json.dumps({"n": 2, "rows": rows}))
    assert load_exclusion_list(str(path)) == {("earnings_org", "a"), ("quartr", "7")}
    assert load_exclusion_list(None) == frozenset()
    path.write_text(json.dumps({"n": 3, "rows": rows + rows[:1]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_exclusion_list(str(path))


def test_exclusion_list_is_pinned_by_sha256_and_row_count(tmp_path):
    import hashlib

    rows = [{"data_source": "earnings_org", "id": "a"}, {"data_source": "quartr", "id": 7}]
    path = tmp_path / "list.json"
    path.write_text(json.dumps({"n": 2, "rows": rows}))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(load_exclusion_list(str(path), digest, 2)) == 2
    with pytest.raises(ValueError, match="sha256"):
        load_exclusion_list(str(path), "0" * 64, 2)
    with pytest.raises(ValueError, match="expected 3"):
        load_exclusion_list(str(path), digest, 3)


@pytest.fixture
def worker(agent_loop, tmp_path):  # noqa: F811
    exclusions = tmp_path / "exclude.json"
    exclusions.write_text(json.dumps({"n": 1, "rows": [{"data_source": "earnings_org", "id": "blocked"}]}))
    config = OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "remax"},
            "data": {"version": 2609},
            "asr": {
                "reference_trajectory": {
                    "enable": True,
                    "adv_cap": 0.5,
                    "clamp_negative": True,
                    "exclude_list": str(exclusions),
                }
            },
            "actor_rollout_ref": {"rollout": {"n": 8, "response_length": 64, "custom": {"stop_token_ids": [101, 102]}}},
        }
    )
    worker = agent_loop["ASRWorker"].__new__(agent_loop["ASRWorker"])
    worker.config = config
    worker.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(char) for char in text])
    namespace = worker._reference_plan.__globals__
    scores = {"reference": {"score": 0.9, **PERFECT}}

    def score_response(config, row, texts, *, extra_info=None):
        if texts[0].endswith(row["reward_model"]["ground_truth"]) and extra_info.get("greedy_reward"):
            return dict(scores["reference"])
        return {"score": 0.0, "word": 0.5}

    namespace["score_response"] = score_response

    class Agent:
        async def greedy_baseline(self, row):
            self.greedy_texts = [STANDARD + "hi"]
            self.greedy_outputs = [
                SimpleNamespace(response_ids=[1, 2, 101], extra_fields={"min_global_steps": 3, "max_global_steps": 3})
            ]
            return self.greedy_texts[0], {"score": 0.0, "word": 0.5}

    worker.make_agent = Agent
    return worker, scores


def prompt(row_id="ok", ground_truth="Hi."):
    return {
        "uid": "u",
        "data_source": "earnings_org",
        "reward_model": {"ground_truth": ground_truth},
        "extra_info": {"id": row_id, "language": "English"},
    }


def run_prompt(worker, row):
    # The greedy-baseline task returns the fields it adds to every session, including the plan.
    return asyncio.run(worker._greedy_fields(row))


def test_injected_reference_replaces_one_sample_with_capped_advantage(worker):
    worker, scores = worker
    result = run_prompt(worker, prompt())
    plan = json.loads(result["asr_reference_traj"])
    # Seven sampled sessions (0..6) plus the reference as session 7.
    assert plan["session_id"] == 7 and plan["n_on_policy"] == 7
    assert plan["response_ids"] == [ord(c) for c in STANDARD + "Hi."] + [101]
    # ReMax advantage = reward - baseline = min(0.9 - 0, 0.5).
    assert float(result["reward_baselines"]) == 0.0 and plan["reward"] == 0.5
    info = plan["reward_extra_info"]
    assert info["luffy_ref_adv_raw"] == 0.9 and info["luffy_ref_capped"] == 1.0 and info["luffy_ref_zeroed"] == 0.0
    assert plan["prompt_info"]["luffy_inject"] == 1.0
    assert plan["greedy_extra_fields"] == {"min_global_steps": 3, "max_global_steps": 3}

    scores["reference"]["score"] = -0.2
    plan = json.loads(run_prompt(worker, prompt())["asr_reference_traj"])
    assert plan["reward"] == 0.0
    assert plan["reward_extra_info"]["luffy_ref_zeroed"] == 1.0


@pytest.mark.parametrize(
    ("row", "reference_scores", "offline", "online", "reason"),
    [
        (prompt("blocked"), PERFECT, 1.0, 0.0, None),
        (prompt(), {**PERFECT, "word_kw": 0.5}, 0.0, 1.0, "lexical"),
        (prompt(ground_truth="."), PERFECT, 0.0, 1.0, "no_lexical"),
        (prompt(ground_truth="x" * 30), PERFECT, 0.0, 0.0, None),
    ],
)
def test_excluded_prompts_keep_seven_on_policy_samples(worker, row, reference_scores, offline, online, reason):
    worker, scores = worker
    scores["reference"] = {"score": 0.3, **reference_scores}
    result = run_prompt(worker, row)
    plan = json.loads(result["asr_reference_traj"])
    assert plan["session_id"] == -1 and plan["n_on_policy"] == 7 and plan["response_ids"] == []
    info = plan["prompt_info"]
    assert info["luffy_inject"] == 0.0
    assert (info["luffy_excluded_offline"], info["luffy_excluded_online"]) == (offline, online)
    if reason:
        assert info[f"luffy_excl_{reason}"] == 1.0
    if row["reward_model"]["ground_truth"] == "x" * 30:
        assert info["luffy_too_long"] == 1.0


def test_disabled_reference_leaves_prompt_untouched(worker):
    worker, _ = worker
    worker.config.asr.reference_trajectory.enable = False
    result = run_prompt(worker, prompt())
    assert "asr_reference_traj" not in result and "__rollout_n__" not in result


def test_reference_output_teacher_forces_plan_on_the_training_prompt(multi_turn_loop):  # noqa: F811
    loop, rows, _ = multi_turn_loop
    row = dict(rows[0])
    sampled = asyncio.run(loop.generate_row(row, {"logprobs": True}, validate=False))
    plan = {
        "session_id": 7,
        "response_ids": [5, 6, 101],
        "reward": 0.4,
        "reward_extra_info": {"luffy_reference": 1.0},
        "greedy_extra_fields": {"min_global_steps": 3, "max_global_steps": 3},
    }
    kwargs = {**row, "asr_segments": [row], "session_id": 7, "asr_reference_traj": json.dumps(plan)}
    output = asyncio.run(loop.run({}, asr_validate=False, **kwargs))
    assert output.prompt_ids == sampled.prompt_ids
    assert output.response_ids == [5, 6, 101] and output.response_mask == [1, 1, 1]
    assert output.response_logprobs == [0.0, 0.0, 0.0]
    assert output.reward_score == 0.4
    assert output.extra_fields["luffy_reference"] is True
    assert output.extra_fields["min_global_steps"] == 3
    features = output.multi_modal_data["multi_modal_inputs"]
    assert torch.equal(
        features["input_audio_embeds"], sampled.multi_modal_data["multi_modal_inputs"]["input_audio_embeds"]
    )


def test_metric_helpers_separate_reference_rows():
    records = [
        {"score": 0.1, "luffy_onpolicy_adv": 0.1, "luffy_inject": 1.0},
        {"score": 0.3, "luffy_onpolicy_adv": -0.1, "luffy_inject": 1.0},
        {"score": 0.9, "luffy_reference": 1.0, "luffy_ref_adv_raw": -0.2, "luffy_ref_adv": 0.0,
         "luffy_ref_capped": 0.0, "luffy_ref_zeroed": 1.0, "luffy_ref_response_length": 5.0},
    ]  # fmt: skip
    asr, prompt_info, reference = split_reward_infos(records)
    assert asr == {"score": [0.1, 0.3]}
    metrics = luffy_reward_metrics(prompt_info, reference, n_on_policy=2)
    assert metrics["luffy/inject_count"] == 1.0 and metrics["luffy/onpolicy_adv_mean"] == 0.0
    assert metrics["luffy/ref_zeroed_count"] == 1.0 and metrics["luffy/ref_adv_raw_neg_frac"] == 1.0

    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 0, 0]])
    flags = torch.tensor([0, 1, 1])  # the last row is padding that copied a reference template
    is_reference = reference_row_mask(flags, mask)
    assert is_reference.tolist() == [False, True, False]
    log_probs = torch.log(torch.tensor([[0.5, 0.5, 1.0], [0.1, 0.9, 0.5], [1.0, 1.0, 1.0]]))
    entropy = torch.tensor([[1.0, 3.0, 9.0], [2.0, 2.0, 2.0], [9.0, 9.0, 9.0]])
    metrics = reference_token_metrics(log_probs, entropy, mask, is_reference)
    assert metrics["luffy/ref_rows"] == 1.0
    assert metrics["luffy/ref_token_prob_mean"] == pytest.approx(0.5)
    assert metrics["luffy/ref_entropy"] == 2.0 and metrics["luffy/onpolicy_entropy"] == 2.0
    assert not any("shaping" in key for key in metrics)


def test_truncated_greedy_still_gives_a_reference_that_ends_with_a_stop_token(worker):
    worker, _ = worker

    class Truncated:
        async def greedy_baseline(self, row):
            # No stop token: the greedy response ran out of length.
            self.greedy_texts = [STANDARD + "hi hi hi"]
            self.greedy_outputs = [SimpleNamespace(response_ids=[1, 2, 3], extra_fields={})]
            return self.greedy_texts[0], {"score": 0.0, "word": 0.5}

    worker.make_agent = Truncated
    result = run_prompt(worker, prompt())
    plan = json.loads(result["asr_reference_traj"])
    assert plan["session_id"] == 7
    # The first configured stop token is appended, and the appended token counts toward the length limit.
    assert plan["response_ids"] == [ord(c) for c in STANDARD + "Hi."] + [101]
    info = plan["prompt_info"]
    assert info["luffy_greedy_truncated"] == 1.0 and info["luffy_ref_stop_appended"] == 1.0


def test_stopped_greedy_counts_as_not_truncated(worker):
    worker, _ = worker
    info = json.loads(run_prompt(worker, prompt())["asr_reference_traj"])["prompt_info"]
    assert info["luffy_greedy_truncated"] == 0.0 and info["luffy_ref_stop_appended"] == 0.0


def test_reference_length_limit_includes_the_stop_token(worker):
    worker, _ = worker
    worker.config.actor_rollout_ref.rollout.response_length = len(STANDARD + "Hi.")
    plan = json.loads(run_prompt(worker, prompt())["asr_reference_traj"])
    assert plan["session_id"] == -1 and plan["prompt_info"]["luffy_too_long"] == 1.0
    worker.config.actor_rollout_ref.rollout.response_length = len(STANDARD + "Hi.") + 1
    plan = json.loads(run_prompt(worker, prompt())["asr_reference_traj"])
    assert plan["session_id"] == 7 and len(plan["response_ids"]) == len(STANDARD + "Hi.") + 1


def reference_config(**overrides):
    config = {
        "data": {"train_batch_size": 64},
        "algorithm": {
            "adv_estimator": "remax",
            "use_kl_in_reward": False,
            "rollout_correction": {
                "rollout_is": "token",
                "rollout_is_batch_normalize": False,
                "rollout_rs": None,
                "bypass_mode": False,
            },
        },
        "actor_rollout_ref": {
            "actor": {
                "policy_loss": {"loss_mode": "gspo"},
                "use_kl_loss": True,
                "ppo_mini_batch_size": 64,
                "ppo_epochs": 1,
            },
            "rollout": {"n": 8, "calculate_log_probs": True, "custom": {"stop_token_ids": [101]}},
        },
        "asr": {
            "reference_trajectory": {
                "enable": True,
                "adv_cap": 0.5,
                "exclude_list": "az://x/list.json",
                "exclude_list_sha256": "0" * 64,
                "exclude_list_rows": 339,
            }
        },
    }
    config = OmegaConf.create(config)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    return config


def test_validate_accepts_the_d_configuration():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # One actor update per step: no warning.
        validate_reference_config(reference_config())
    # Disabled reference mode never rejects anything.
    validate_reference_config(
        reference_config(**{"asr.reference_trajectory.enable": False, "algorithm.use_kl_in_reward": True})
    )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("algorithm.rollout_correction.rollout_is_batch_normalize", True, "rollout_is_batch_normalize"),
        ("algorithm.use_kl_in_reward", True, "use_kl_in_reward"),
        ("actor_rollout_ref.rollout.calculate_log_probs", False, "calculate_log_probs"),
        ("algorithm.rollout_correction.bypass_mode", True, "bypass_mode"),
        ("algorithm.rollout_correction.rollout_rs", "token", "rejection sampling"),
        ("algorithm.adv_estimator", "grpo", "remax"),
        ("actor_rollout_ref.rollout.n", 1, "n >= 2"),
        ("asr.reference_trajectory.adv_cap", -0.1, "adv_cap"),
        ("asr.reference_trajectory.exclude_list_sha256", None, "exclude_list_sha256"),
        ("asr.reference_trajectory.exclude_list_rows", None, "exclude_list_rows"),
        ("actor_rollout_ref.rollout.custom.stop_token_ids", [], "stop_token_ids"),
        ("ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF", "1", "VERL_FUSE_OLD_LOG_PROB_REF"),
    ],
)
def test_validate_rejects_unsupported_combinations(key, value, match):
    with pytest.raises(ValueError, match=match):
        validate_reference_config(reference_config(**{key: value}))


def test_batch_normalize_is_allowed_without_rollout_is():
    # Without IS weights there is nothing to normalize, so the flag is inert.
    validate_reference_config(
        reference_config(
            **{
                "algorithm.rollout_correction.rollout_is": None,
                "algorithm.rollout_correction.rollout_is_batch_normalize": True,
            }
        )
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("actor_rollout_ref.actor.ppo_epochs", 2), ("actor_rollout_ref.actor.ppo_mini_batch_size", 32)],
)
def test_validate_warns_on_more_than_one_update_per_step(key, value):
    with pytest.warns(UserWarning, match="2 actor updates per step"):
        validate_reference_config(reference_config(**{key: value}))
