# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ruff: noqa: F811
"""方向 A CPU 契约测试；不启动 Ray 服务、vLLM 或任何 GPU 作业。"""

import ast
import asyncio
import copy
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_concurrent_greedy import make_worker, parent, summary

import recipe.phimm
from recipe.phimm.agentic import display_clean as cleaner
from recipe.phimm.agentic.display_clean_injection import (
    clamp_injected_advantages,
    clean_candidate,
    eligible_display,
    lexical_delta,
    overwrite_injected_log_probs,
    validate_clean_injection,
)

HEADER = "<src=English><tgt=English>\n<READABLE>\n"
RELEASE = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
PREFIX = "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_dispclean_v4_deadlock_"


def config(arm="a1", overrides=()):
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(RELEASE), version_base=None):
        return compose(config_name=PREFIX + arm + "_200", overrides=list(overrides))


# 来自生产源 asr-exp-results@847d513831f4b619e890a4f93e95d23886b70a62，
# reports/2026-12/prod-jprime-spgi-display-plan-20261225/scripts/clean_v4_generate.py。
# AST 指纹覆盖原生产函数（含 guard）；避免测试依赖外部仓库或网络。
PRODUCTION_AST = {
    "_norm_key": "3fc565f3916b60233b5fc69b4cf60909772f7bba9ef5d86cd4378e9076c95982",
    "_has_digit": "3340d14d8272122d545d0b6711457939373f9a9b1579ff1f990efcd2d10f3f6e",
    "_ends_sentence": "55af6476ad8cd899b28898efb518952fdf4393444546243802290bfbf657f418",
    "_ends_comma": "db78acebdfdfb1f5ada140d19db7c2fc14c8e6b96c1ad1ad77d95e7f96079cdc",
    "_strip_trailing_comma": "c4c81b9220707dae7992ba5c87f162885bfc07ecd4c04c2711a2839f8b54d649",
    "_first_alpha_is_upper": "86029a13fbc73582182716891fab02a405f1cbd711edcce70d6075bf86021ac0",
    "_count_hes": "41e9867fc60dccdf4a6732c2d0a78b3ef0a4edf034a22611c712222d710d39f6",
    "_surface_audit": "fb64c44e3e4461a0df56f23421b3e8e2e2cbf3d8c587b1c5f9dccc641ad842df",
    "_clean_v4_core": "6cd4add91523084a8bbe456dd3af217b40bfe3243a3b563e5073fe36e15f5ae8",
    "clean_v4": "b5fc42eb5fa94bea79ea6c5aa011d93546c72f965e9c04927a89a5db76061e1d",
}
PRODUCTION_CASES = [
    ("The price of, uh, uh, um, um, growth is er, 35.2%.", "The price of, uh, uh, um, um, growth is er, 35.2%."),
    (
        "Revenue in 2020, 2020 was 2%, 2% and USD 10, 10 million.",
        "Revenue in 2020, 2020 was 2%, 2% and USD 10, 10 million.",
    ),
    ("Revenue ex- TSB grew p- near 10%.", "Revenue ex- TSB grew p- near 10%."),
    ("So I mean, we, we saw growth.", "So I mean, we saw growth."),
    ("We are, you know, looking at USD 8,200 or 35.2%.", "We are looking at USD 8,200 or 35.2%."),
    (
        "As you know, we continue. It grew, you know. You know, we saw growth.",
        "As you know, we continue. It grew, you know. You know, we saw growth.",
    ),
    ("You know, I saw growth.", "I saw growth."),
    ("The, the company grew in in Q3 when you when you look.", "The company grew in Q3 when you look."),
]


def test_production_function_equivalence():
    for name, digest in PRODUCTION_AST.items():
        node = ast.parse(inspect.getsource(getattr(cleaner, name))).body[0]
        assert hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest() == digest
    # clean_v3.py 的第二次（最终生效）KEEP_DOUBLE 定义，不能抄首次定义。
    assert cleaner.KEEP_DOUBLE == frozenset(
        (
            "had that is very so bye no yeah now well really go ha oh fall spring summer winter "
            "yes okay ok la na da hey much far long her"
        ).split()
    )


@pytest.mark.parametrize("original,expected", PRODUCTION_CASES)
def test_production_eight_cases(original, expected):
    assert cleaner.clean_v4(original) == (expected, False, {})
    assert not any(cleaner._surface_audit(original, expected).values())


@pytest.mark.parametrize(
    "original,expected,changed",
    [
        ("We are  ready.", "We are  ready.", False),
        ("  ", "  ", False),
        ("We grew,, today.", "We grew,, today.", False),
        ("Only you know, John, the answer.", "Only John, the answer.", True),
        ("As you know, revenue grew.", "As you know, revenue grew.", False),
        ("Do you know, John, the answer?", "Do you know, John, the answer?", False),
        ("You know, we grew.", "You know, we grew.", False),
        ("Revenue is 2%, 2% and Q3 Q3.", "Revenue is 2%, 2% and Q3 Q3.", False),
        ("We heard New York new york today.", "We heard New york today.", True),
    ],
)
def test_strict_trigger_and_recorded_edges(original, expected, changed):
    result = cleaner.clean_display_body(original)
    assert (result.text, result.changed) == (expected, changed)
    assert (result.removed_words > 0) == changed


def test_guard_real_rejection_and_target_diagnostics():
    result = cleaner.clean_display_body("you know, I grew.")
    assert result.guard_rejected and "cap_start_changed" in result.reasons
    assert not result.changed and result.removed_words == 0
    result = cleaner.clean_display_body("We are, you know, we we grew.")
    assert (result.removed_words, result.you_know_removed, result.repeat_removed) == (3, 1, 1)


class Tokenizer:
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, text, **kwargs):
        return [ord(c) + 10 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i - 10) for i in ids if i != 0)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_candidate_segment_headers_stops_and_long_fallback(k):
    tokenizer = Tokenizer()
    texts = [HEADER + "We are, you know, growing." + "\n" for _ in range(k)]
    outputs = [
        SimpleNamespace(response_ids=tokenizer.encode(t) + [0], extra_fields={"min_global_steps": 7}) for t in texts
    ]
    plan, diagnostics = clean_candidate(tokenizer, outputs, texts, 768)
    assert diagnostics["triggered"] == 1
    assert plan["texts"] == [HEADER + "We are growing.\n"] * k
    assert all(ids[-1] == 0 for ids in plan["ids"])
    assert plan["extra_fields"] == [{"min_global_steps": 7}] * k
    # A growing tokenizer is possible even for delete-only text; do not truncate it.
    tokenizer.encode = lambda text, **kwargs: [42] * 769
    tokenizer.decode = lambda ids, **kwargs: HEADER + "We are growing.\n"
    plan, diagnostics = clean_candidate(tokenizer, outputs, texts, 768)
    assert plan is None and diagnostics["too_long"] == 1


@pytest.mark.parametrize(
    "source,language",
    [("earnings_org", "English"), ("jpyn_train_display", "Japanese"), ("earnings_org_display", "Japanese")],
)
def test_route_isolation(source, language):
    assert not eligible_display(config(), {"data_source": source, "extra_info": {"language": language}})


def make_display_loop(
    multi_turn_loop,
    monkeypatch,
    *,
    enable=True,
    source="earnings_org_display",
    language="English",
    k=2,
    gain=0.9,
    trigger=True,
):
    loop, original_rows, generated = multi_turn_loop
    rows = [copy.deepcopy(original_rows[i % 2]) for i in range(k)]
    loop.tokenizer.decode = lambda ids, **kwargs: "".join(chr(i - 256) for i in ids if i not in (99, 100, 101))
    loop.tokenizer.eos_token_id = 101
    loop.tokenizer.all_special_ids = [99, 100, 101]
    text = HEADER + ("We are, you know, growing." if trigger else "We are growing.")
    generated[:] = [loop.tokenizer.encode(text) + [101]] * 2
    for row in rows:
        row.update(data_source=source, extra_info={"language": language})
    loop.config.asr = {"context_aware": {"enable": True}, "display_clean_injection": {"enable": enable, "probe": True}}
    loop.rollout_config.prompt_length = 2048
    loop.rollout_config.response_length = 768
    worker, records, queue = make_worker(loop, monkeypatch)
    worker.config.actor_rollout_ref.rollout.n = 16

    def score(config, row, texts, extra_info=None):
        if not (extra_info or {}).get("greedy_reward"):
            return {"score": 0.0, "word": 0.1}
        return {"score": 0.05 + (gain if "you know" not in " ".join(texts) and trigger else 0), "word": 0.1}

    monkeypatch.setitem(loop.run.__globals__, "score_response", score)
    prompt = parent(rows)
    prompt["extra_info"] = {"language": language}
    return loop, worker, records, queue, prompt


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("gain,injected", [(-0.02, False), (0.0, False), (0.9, True)])
def test_real_worker_n16_delta_gate_and_generated_history(multi_turn_loop, monkeypatch, k, gain, injected):
    loop, worker, records, queue, prompt = make_display_loop(multi_turn_loop, monkeypatch, k=k, gain=gain)
    asyncio.run(worker._run_prompt(prompt, {"logprobs": True}, {"validate": False}))
    assert queue.async_kv_put.call_args.kwargs["tag"] == {"status": "finished"}
    assert len(records) == 16
    assert loop.server_manager.generate.await_count == 17 * k  # 16 + greedy；候选不调用 vLLM。
    for outputs, kwargs in records:
        outputs = outputs if isinstance(outputs, list) else [outputs]
        chosen = kwargs["session_id"] == 15 and injected
        assert all(o.extra_fields["is_injected_clean"] == chosen for o in outputs)
        for i, output in enumerate(outputs):
            assert output.response_ids[-1] == 101
            assert loop.tokenizer.decode(output.response_ids).startswith(HEADER)
            if chosen:
                assert output.reward_score == pytest.approx(gain)
                assert "you know" not in loop.tokenizer.decode(output.response_ids)
                assert output.extra_fields["min_global_steps"] in (3, 4)
                if i:
                    assert output.extra_fields["asr_previous_context"] == "Previous context: We are growing."
    assert not worker._greedy_tasks


@pytest.mark.parametrize(
    "source,language,trigger",
    [
        ("earnings_org", "English", True),
        ("jpyn_train_display", "Japanese", True),
        ("earnings_org_display", "English", False),
    ],
)
def test_noninjected_n16_training_fields_unchanged(multi_turn_loop, monkeypatch, source, language, trigger):
    def run(enable):
        loop, worker, records, _, prompt = make_display_loop(
            multi_turn_loop, monkeypatch, enable=enable, source=source, language=language, trigger=trigger
        )
        asyncio.run(worker._run_prompt(prompt, {"logprobs": True}, {"validate": False}))
        result = {}
        for outputs, kwargs in records:
            outputs = outputs if isinstance(outputs, list) else [outputs]
            result[kwargs["session_id"]] = summary(outputs)
        return result

    assert run(False) == run(True)


def test_delta_constant_and_advantage_clamp_logprob_mask():
    assert lexical_delta(0.03, 0.05) == pytest.approx(-0.02)
    nested = lambda rows: torch.nested.as_nested_tensor(
        [torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged
    )
    data = TensorDict(
        {
            "old_log_probs": nested([[-0.1, -0.2], [-0.3]]),
            "rollout_log_probs": nested([[0, 0], [-4]]),
            "advantages": nested([[0.9, 0.9], [-0.4]]),
            "response_mask": nested([[1, 1], [1]]),
        },
        batch_size=2,
    )
    # Test the same dictionary interface provided by TQ's NonTensorStack.
    fields = {**dict(data.items()), "extra_fields": [{"is_injected_clean": True}, {}]}
    overwritten = overwrite_injected_log_probs(fields).unbind()
    assert overwritten[0].tolist() == pytest.approx([-0.1, -0.2])
    assert overwritten[1].tolist() == [-4]
    rows, values, clamps = clamp_injected_advantages(fields, 0.5, [False, False])
    assert rows.unbind()[0].tolist() == [0.5, 0.5]
    assert rows.unbind()[1].tolist() == pytest.approx([-0.4])
    assert values == [0.5] and clamps == [1.0]


@pytest.mark.parametrize(
    "override",
    [
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF=1",
        "algorithm.rollout_correction.bypass_mode=true",
        "algorithm.remax_norm_by_rms=true",
        "asr.segment_cf.enable=true",
        "trainer.v1.trainer_mode=colocate_async",
        "actor_rollout_ref.rollout.calculate_log_probs=false",
        "actor_rollout_ref.rollout.n=8",
        "+opd.fused_old_log_prob=true",
        "+distillation.teacher_models.teacher_model.model_path=teacher",
    ],
)
def test_fail_closed_unsupported_paths(override):
    with pytest.raises(ValueError, match="display_clean_injection"):
        validate_clean_injection(config(overrides=[override]))


def test_fusion_env_and_disabled_zero_side_effect(monkeypatch):
    monkeypatch.setenv("VERL_FUSE_OLD_LOG_PROB_REF", "1")
    with pytest.raises(ValueError, match="VERL_FUSE"):
        validate_clean_injection(config())
    validate_clean_injection(config("c0"))


def test_hydra_strict_two_arm_and_smoke():
    c0, a1 = config("c0"), config()
    validate_clean_injection(a1)
    assert c0.trainer.total_training_steps == a1.trainer.total_training_steps == 200
    assert c0.asr.full_batch_actor_update is False
    assert c0.actor_rollout_ref.actor.optim.lr == 1.6e-6
    assert c0.actor_rollout_ref.actor.optim.lr_warmup_steps == 20
    assert c0.actor_rollout_ref.model.lora_rank == 320
    assert c0.actor_rollout_ref.model.lora_alpha == 640
    assert c0.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FUSE_OLD_LOG_PROB_REF == "0"
    assert "global_step_2400/qwen_hf" in c0.actor_rollout_ref.model.path
    for cfg in (c0, a1):
        cfg.trainer.experiment_name = "same-name"
        cfg.asr.display_clean_injection.enable = False
    assert OmegaConf.to_container(c0, resolve=True) == OmegaConf.to_container(a1, resolve=True)
    smoke = config(overrides=["trainer.total_training_steps=20"])
    assert smoke.asr.expected_training_steps == 20


def load_trainer_hooks():
    """执行真实 trainer hook AST，只隔离 TQ/训练器运行时。"""
    from collections import defaultdict

    import numpy as np

    from recipe.phimm.agentic import display_clean_injection as injection

    path = Path(recipe.phimm.__file__).parent / "agentic/trainer.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "ASRTrainerMixin"
    )
    namespace = {
        "torch": torch,
        "TensorDict": TensorDict,
        "np": np,
        "defaultdict": defaultdict,
        "tq": SimpleNamespace(),
        "opd_fused_old_log_prob": lambda config: False,
        "opd_teacher_path": lambda config: None,
        "cf_segment_normalize": lambda config: False,
        "remax_norm_by_rms_enabled": lambda config: False,
        "remax_norm_min_segments": lambda config: None,
        **{
            name: getattr(injection, name)
            for name in (
                "clean_enabled",
                "clean_probes",
                "clean_options",
                "validate_clean_injection",
                "overwrite_injected_log_probs",
                "clamp_injected_advantages",
            )
        },
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_trainer_order_mask_advantage_and_disabled_no_tq(monkeypatch):
    namespace = load_trainer_hooks()
    calls = []
    nested = lambda values: torch.nested.as_nested_tensor([torch.tensor(v) for v in values], layout=torch.jagged)
    fields = {
        "extra_fields": [{"is_injected_clean": True}, {}],
        "old_log_probs": nested([[-0.2, -0.3], [-0.4]]),
        "rollout_log_probs": nested([[0.0, 0.0], [-4.0]]),
        "advantages": nested([[1.1, 1.1], [-0.8]]),
        "response_mask": nested([[1.0, 1.0], [1.0]]),
    }
    writes = []

    def get(**kwargs):
        calls.append("get")
        return fields

    def put(**kwargs):
        writes.append(kwargs["fields"])
        return batch

    namespace["tq"].kv_batch_get = get
    namespace["tq"].kv_batch_put = put

    class Base:
        def _compute_old_log_prob(self, batch, metrics):
            calls.append("old")
            return batch

        def _compute_advantage(self, batch, metrics):
            calls.append("advantage")
            return batch

    class Trainer(namespace["ASRTrainerMixin"], Base):
        pass

    trainer = Trainer()
    trainer.config = config()

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.keys)

    batch = Batch(keys=["p_15_0", "p_0_0"], tags=[{}, {}], partition_id="train")
    trainer._compute_old_log_prob(batch, {})
    assert calls == ["old", "get"]
    assert writes[-1]["rollout_log_probs"].unbind()[0].tolist() == pytest.approx([-0.2, -0.3])
    assert writes[-1]["rollout_log_probs"].unbind()[1].tolist() == [-4]
    metrics = {}
    trainer._compute_advantage(batch, metrics)
    assert calls[-2:] == ["advantage", "get"]
    assert writes[-1]["advantages"].unbind()[0].tolist() == [0.5, 0.5]
    assert writes[-1]["advantages"].unbind()[1].tolist() == pytest.approx([-0.8])
    assert metrics["display_clean/advantage_clamp_frac"] == 1
    trainer.config = config("c0")
    calls.clear()
    writes.clear()
    trainer._compute_old_log_prob(batch, {})
    trainer._compute_advantage(batch, {})
    assert calls == ["old", "advantage"] and writes == []


def load_actor_probe():
    """执行真实 loss 和 worker 探针；不用导入 GPU engine。"""
    from functools import partial

    path = Path(recipe.phimm.__file__).parent / "agentic/display_clean_actor.py"
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef | ast.ClassDef)]
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
    namespace = {
        "torch": torch,
        "partial": partial,
        "TrainingWorker": object,
        "ActorRolloutRefWorker": object,
        "no_padding_2_padding": lambda log_probs, data: log_probs,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_actual_loss_probe_observes_later_minibatch_ratio_without_changing_gradient():
    namespace = load_actor_probe()
    loss_fn = lambda config, output, data, dp_group: (output["log_probs"].square().sum(), {"original": 7})
    namespace["ppo_loss"] = loss_fn

    class Data(dict):
        def select(self, *fields):
            return SimpleNamespace(to_padded_tensor=lambda: {key: self[key] for key in fields})

    data = Data(
        extra_fields=[{"is_injected_clean": True}, {}],
        old_log_probs=torch.tensor([[-1.0, -1.0], [-2.0, -2.0]]),
        response_mask=torch.ones(2, 2),
    )
    log_probs = torch.tensor([[-0.5, -0.5], [-2.0, -2.0]], requires_grad=True)
    chunks = []
    cfg = SimpleNamespace(clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None)
    loss, metrics = namespace["clean_probe_loss"](cfg, {"log_probs": log_probs}, data, chunks=chunks)
    loss.backward()
    assert torch.equal(log_probs.grad, 2 * log_probs.detach())
    assert metrics == {"original": 7}
    assert chunks[0].tolist() == pytest.approx([torch.exp(torch.tensor(0.5)).item(), 1, 1])
    assert not chunks[0].requires_grad
    stats = namespace["injected_ratio_stats"](
        data["old_log_probs"], data["old_log_probs"], data["response_mask"], torch.tensor([True, False]), 0.2, 0.2
    )
    assert [s.item() for s in stats] == [1, 0, 1]


def test_actual_actor_optimizer_update_counter_and_metrics(monkeypatch):
    namespace = load_actor_probe()

    # Rebuild the production subclasses with tiny CPU runtime parents.
    class TrainingBase:
        def train_batch(self, data):
            return data

    class ActorBase:
        def init_model(self):
            self.actor = namespace["CleanProbeTrainingWorker"]()
            self.actor.engine = SimpleNamespace(get_data_parallel_group=lambda: None)
            self.actor.set_loss_fn = Mock()
            self.loss_fn = SimpleNamespace(keywords={"config": object()})

        def update_actor(self, data):
            for _ in range(3):
                self.actor.train_batch(data)
                self.clean_chunks.append(torch.tensor([2.0, 0.0, 2.0]))
            return {"metrics": {}}

    namespace.update(
        TrainingWorker=TrainingBase,
        ActorRolloutRefWorker=ActorBase,
        tu=SimpleNamespace(get=lambda data, key: data[key]),
    )
    path = Path(recipe.phimm.__file__).parent / "agentic/display_clean_actor.py"
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef)]
    for node in nodes:
        for method in node.body:
            if isinstance(method, ast.FunctionDef):
                method.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group: None)
    worker = namespace["CleanProbeActorRolloutRefWorker"]()
    worker.init_model()
    output = worker.update_actor({})
    assert output["metrics"] == {
        "display_clean/seq_ratio": [1.0],
        "display_clean/clip_frac": [0.0],
        "display_clean/optimizer_updates": [3],
    }
    assert worker.clean_chunks == []


def test_production_vote_constant_and_legal_you_know_rejection():
    from recipe.phimm.agentic.scoring import score_response

    cfg = config()
    row = {
        "data_source": "earnings_org_display",
        "reward_model": {"ground_truth": "Only you know, John, the answer."},
        "extra_info": {"language": "English"},
    }
    greedy = [HEADER + "Only you know, John, the answer."]
    candidate = [HEADER + "Only John, the answer."]
    baseline = score_response(cfg, row, greedy)
    info = {**row["extra_info"], "greedy_reward": baseline}
    greedy_self = score_response(cfg, row, greedy, extra_info=info)
    cand_score = score_response(cfg, row, candidate, extra_info=info)
    assert baseline["score"] == 0
    assert greedy_self["score"] == pytest.approx(0.05)
    assert lexical_delta(cand_score["score"], greedy_self["score"]) < 0
    # 同样的删除在 reference 不含插入词时才获正向词法信号。
    row["reward_model"]["ground_truth"] = "Only John, the answer."
    baseline = score_response(cfg, row, greedy)
    info["greedy_reward"] = baseline
    greedy_self = score_response(cfg, row, greedy, extra_info=info)
    cand_score = score_response(cfg, row, candidate, extra_info=info)
    assert lexical_delta(cand_score["score"], greedy_self["score"]) > 0
