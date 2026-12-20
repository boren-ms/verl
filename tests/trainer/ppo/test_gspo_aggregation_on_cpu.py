"""核对 GSPO 聚合开关、历史逐位兼容和 F7 的正则隔离。"""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]


class ActorOptions(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


def load_functions(path, names, namespace):
    definitions = [
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in definitions} == set(names)
    for definition in definitions:
        definition.decorator_list = []
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)


@pytest.fixture
def production():
    namespace = {"torch": torch, "Optional": Optional, "Any": Any, "ActorConfig": ActorOptions}
    load_functions(ROOT / "verl/utils/torch_functional.py", ["masked_sum", "masked_mean"], namespace)
    namespace["verl_F"] = SimpleNamespace(masked_sum=namespace["masked_sum"], masked_mean=namespace["masked_mean"])
    load_functions(
        ROOT / "verl/trainer/ppo/core_algos.py",
        ["agg_loss", "compute_policy_loss_gspo", "kl_penalty", "kl_penalty_forward"],
        namespace,
    )
    return namespace


def options(enabled=False, regularization=None):
    return ActorOptions(
        gspo_respect_loss_agg_mode=enabled,
        regularization_loss_agg_mode=regularization,
        loss_agg_mode="token-mean",
        clip_ratio=0.2,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        global_batch_info={},
        loss_scale_factor=None,
        policy_loss={"loss_mode": "gspo"},
        use_kl_loss=True,
        kl_loss_coef=0.001,
        kl_loss_type="low_var_kl",
        entropy_coeff=0.02,
    )


def legacy_gspo(old, current, advantages, mask, weights, config, aggregate):
    lengths = torch.sum(mask, dim=-1).clamp(min=1)
    sequence_log_ratio = torch.sum((current - old) * mask, dim=-1) / lengths
    log_ratio = current - current.detach() + sequence_log_ratio.detach().unsqueeze(-1)
    ratio = torch.exp(torch.clamp(log_ratio, max=10.0))
    raw = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1 - config.clip_ratio_low, 1 + config.clip_ratio_high)
    losses = torch.maximum(raw, clipped)
    if weights is not None:
        losses = losses * weights
    return aggregate(losses, mask, "seq-mean-token-mean", **config.global_batch_info)


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_off_loss_and_gradient_are_bitwise_legacy(production, mode, weighted, dtype):
    generator = torch.Generator().manual_seed(73)
    old = torch.randn(4, 7, generator=generator, dtype=dtype)
    current = (old + torch.tensor([0.002, -0.002, 0.0001, 0.0])[:, None]).requires_grad_()
    reference = current.detach().clone().requires_grad_()
    advantages = torch.tensor([1.0, -1.0, 0.4, -0.7])[:, None].expand_as(old)
    mask = torch.arange(7)[None, :] < torch.tensor([7, 3, 5, 0])[:, None]
    weights = torch.rand(4, 7, generator=generator, dtype=dtype) if weighted else None
    config = options()
    config.global_batch_info = {"dp_size": 2, "global_batch_size": 6, "batch_num_tokens": 30}
    actual, _ = production["compute_policy_loss_gspo"](old, current, advantages, mask, mode, config, weights)
    expected = legacy_gspo(old, reference, advantages, mask, weights, config, production["agg_loss"])
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, current)[0], torch.autograd.grad(expected, reference)[0])


@pytest.mark.parametrize("enabled", [False, True])
def test_length_weights_50_and_768(production, enabled):
    lengths = torch.tensor([50, 768])
    mask = torch.arange(768)[None, :] < lengths[:, None]
    old = torch.zeros(2, 768, dtype=torch.float64)
    current = old.clone().requires_grad_()
    advantages = torch.tensor([1.0, -2.0], dtype=torch.float64)[:, None].expand_as(old)
    config = options(enabled)
    loss, _ = production["compute_policy_loss_gspo"](old, current, advantages, mask, "token-mean", config)
    gradient = torch.autograd.grad(loss, current)[0]
    if enabled:
        expected_loss = (-50 + 2 * 768) / 818
        weights = torch.tensor([1 / 818, 1 / 818], dtype=torch.float64)
    else:
        expected_loss = 0.5
        weights = torch.tensor([1 / (2 * (50 + 1e-8)), 1 / (2 * (768 + 1e-8))], dtype=torch.float64)
    assert loss.item() == pytest.approx(expected_loss)
    for index, length in enumerate(lengths):
        expected = -advantages[index, 0] * weights[index]
        torch.testing.assert_close(gradient[index, :length], expected.expand(length))
        assert torch.count_nonzero(gradient[index, length:]) == 0
    if enabled:
        assert (weights[1] / weights[0]).item() == 1
        assert (weights[1] * 768 / (weights[0] * 50)).item() == pytest.approx(15.36)


class Data(dict):
    def select(self, *fields):
        return Data({field: self[field] for field in fields})

    def to_padded_tensor(self):
        return self


class Metric:
    def __init__(self, value, aggregation):
        self.value = value

    @staticmethod
    def from_dict(values, aggregation):
        return values


@pytest.mark.parametrize("regularization", [None, "seq-mean-token-mean"])
@pytest.mark.parametrize("enabled", [False, True])
def test_real_ppo_keeps_kl_and_entropy_independent_of_pg(production, regularization, enabled):
    production.update(
        TensorDict=Data,
        Metric=Metric,
        AggregationType=SimpleNamespace(SUM="sum", MEAN="mean"),
        no_padding_2_padding=lambda value, data: value,
        get_policy_loss_fn=lambda name: production["compute_policy_loss_gspo"],
    )
    load_functions(ROOT / "verl/workers/utils/losses.py", ["ppo_loss"], production)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    current = torch.tensor([[0.1, 0.2, 0.0, 0.0], [0.3, 0.5, 0.7, 0.9]], dtype=torch.float64, requires_grad=True)
    entropy = current.square()
    data = Data(
        response_mask=mask,
        old_log_probs=current.detach().clone(),
        advantages=torch.tensor([[1.0] * 4, [-1.0] * 4]),
        ref_log_prob=torch.zeros_like(current),
        dp_size=1,
        batch_num_tokens=6,
        global_batch_size=2,
    )
    config = options(enabled, regularization)
    actual, metrics = production["ppo_loss"](config, {"log_probs": current, "entropy": entropy}, data)
    aggregate = production["agg_loss"]
    expected_mode = regularization or "token-mean"
    kl = production["kl_penalty"](current, data["ref_log_prob"], config.kl_loss_type)
    expected_kl = aggregate(kl, mask, expected_mode, **config.global_batch_info)
    expected_entropy = aggregate(entropy, mask, expected_mode, **config.global_batch_info)
    assert torch.equal(metrics["kl_loss"].value, expected_kl)
    assert torch.equal(metrics["actor/entropy_loss"].value, expected_entropy)
    pg_loss, _ = production["compute_policy_loss_gspo"](
        data["old_log_probs"], current, data["advantages"], mask, "token-mean", config
    )
    expected = pg_loss - config.entropy_coeff * expected_entropy + config.kl_loss_coef * expected_kl
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, current, retain_graph=True)[0], torch.autograd.grad(expected, current)[0]
    )


def test_config_defaults_and_f7_only_change_pg_and_identity():
    tree = ast.parse((ROOT / "verl/workers/config/actor.py").read_text())
    actor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ActorConfig")
    defaults = {node.target.id: node.value for node in actor.body if isinstance(node, ast.AnnAssign)}
    assert ast.literal_eval(defaults["gspo_respect_loss_agg_mode"]) is False
    assert ast.literal_eval(defaults["regularization_loss_agg_mode"]) is None
    yaml_defaults = OmegaConf.load(ROOT / "verl/trainer/config/actor/actor.yaml")
    assert yaml_defaults.gspo_respect_loss_agg_mode is False
    assert yaml_defaults.regularization_loss_agg_mode is None
    recipe = OmegaConf.to_container(
        OmegaConf.load(ROOT / "plugins/phimm/src/recipe/phimm/config/v2611_dev/opd2b/rl_sc23_f7.yaml")
    )
    assert recipe == {
        "defaults": ["rl_sc23@_global_", "_self_"],
        "actor_rollout_ref": {
            "actor": {
                "gspo_respect_loss_agg_mode": True,
                "loss_agg_mode": "token-mean",
                "regularization_loss_agg_mode": "seq-mean-token-mean",
            }
        },
        "trainer": {"experiment_name": "opd2b_rl_sc23_f7"},
        "critic": {"loss_agg_mode": "seq-mean-token-mean"},
        "asr": {"detailed_rollout_dump": True},
    }


def test_resolved_f7_has_no_data_reward_critic_or_regularizer_drift():
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(ROOT / "plugins/phimm/src/recipe/phimm/config"), version_base=None):
        baseline, variant = [
            compose(
                config_name=f"v2611_dev/opd2b/{name}",
                overrides=[f"hydra.searchpath=[file://{ROOT / 'verl/trainer/config'}]"],
            )
            for name in ("rl_sc23", "rl_sc23_f7")
        ]
    assert (
        variant.actor_rollout_ref.actor.regularization_loss_agg_mode == baseline.actor_rollout_ref.actor.loss_agg_mode
    )
    assert variant.critic.loss_agg_mode == baseline.critic.loss_agg_mode
    variant.actor_rollout_ref.actor.gspo_respect_loss_agg_mode = False
    variant.actor_rollout_ref.actor.loss_agg_mode = baseline.actor_rollout_ref.actor.loss_agg_mode
    variant.actor_rollout_ref.actor.regularization_loss_agg_mode = None
    assert variant.asr.detailed_rollout_dump and not baseline.asr.detailed_rollout_dump
    variant.asr.detailed_rollout_dump = False
    variant.trainer.experiment_name = baseline.trainer.experiment_name
    assert OmegaConf.to_container(variant, resolve=True) == OmegaConf.to_container(baseline, resolve=True)
