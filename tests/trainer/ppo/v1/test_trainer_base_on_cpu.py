# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from unittest.mock import Mock, patch

import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _CustomSampler:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _trainer_with_filter_groups(filter_groups: dict, trainer_mode: str = "sync") -> _StubTrainer:
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = trainer_mode
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"filter_groups": filter_groups},
            "data": {"train_batch_size": 64, "gen_batch_size": 8},
            "reward": {"reward_model": {"enable": False, "enable_resource_pool": False}},
            "trainer": {
                "v1": {
                    trainer_mode: {},
                    "sampler": {
                        "custom_sampler": None,
                        "max_off_policy_threshold": 1,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                    },
                }
            },
        }
    )
    return trainer


def test_builtin_sampler_class_follows_trainer_mode():
    sync_sampler = _trainer_with_filter_groups({"enable": False}, trainer_mode="sync")._build_replay_buffer()
    async_samplers = [
        _trainer_with_filter_groups({"enable": True, "metric": "acc"}, trainer_mode=mode)._build_replay_buffer()
        for mode in ("colocate_async", "separate_async")
    ]

    assert type(sync_sampler) is ReplayBuffer
    assert all(type(sampler) is ReplayBufferAsync for sampler in async_samplers)
    assert all(sampler.filter_groups_metric == "acc" for sampler in async_samplers)
    assert all(sampler.train_batch_size is None for sampler in async_samplers)
    assert all(sampler.gen_batch_size is None for sampler in async_samplers)


def test_custom_sampler_skips_builtin_filter_groups_validation():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})
    trainer.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "CustomSampler"}

    with (
        patch("verl.trainer.ppo.v1.trainer_base.load_extern_type", return_value=_CustomSampler),
        patch.object(trainer, "_resolve_filter_groups_metric") as resolve_filter_groups_metric,
    ):
        sampler = trainer._build_replay_buffer()

    resolve_filter_groups_metric.assert_not_called()
    assert isinstance(sampler, _CustomSampler)
    assert "filter_groups_metric" not in sampler.kwargs
    assert "train_batch_size" not in sampler.kwargs
    assert "gen_batch_size" not in sampler.kwargs
    assert "max_inflight_gen_batches" not in sampler.kwargs
    assert "sync_refill_failed_groups" not in sampler.kwargs


def test_builtin_filter_groups_uses_default_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})

    sampler = trainer._build_replay_buffer()

    assert sampler.filter_groups_metric == "acc"
    assert sampler.train_batch_size == 64
    assert sampler.gen_batch_size == 1
    assert sampler.max_inflight_gen_batches == 1


def test_builtin_filter_groups_forwards_configured_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_inflight_gen_batches": 3})

    sampler = trainer._build_replay_buffer()

    assert sampler.max_inflight_gen_batches == 3


def test_builtin_sync_failure_refill_forces_single_prompt_generation():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True

    sampler = trainer._build_replay_buffer()

    assert sampler.sync_refill_failed_groups is True
    assert sampler.gen_batch_size == 1


def test_sync_failure_refill_overrides_dataloader_generation_batch_size():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True
    trainer.config.data.update(
        {
            "train_files": [],
            "val_files": [],
            "train_max_samples": -1,
            "val_max_samples": -1,
            "dataloader_num_workers": 0,
            "val_batch_size": 1,
            "validation_shuffle": False,
        }
    )
    trainer.config.trainer.total_epochs = 1
    trainer.config.trainer.total_training_steps = None
    trainer.parameter_sync_step = 1
    trainer.tokenizer = None
    trainer.processor = None

    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", side_effect=[[{}, {}], [{}]]),
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
        patch("verl.trainer.ppo.v1.trainer_base.StatefulDataLoader") as dataloader,
        patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning,
    ):
        trainer._init_dataloader()

    assert trainer.config.data.gen_batch_size == 1
    assert dataloader.call_args_list[0].kwargs["batch_size"] == 1
    warning.assert_any_call("data.gen_batch_size=8 is overridden to 1.")


def _init_mixed_dataloader(actor_horizon=-1, critic_horizon=-1, parameter_sync_step=1):
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.data.update(
        {
            "train_files": [],
            "val_files": [],
            "train_batch_size": 68,
            "gen_batch_size": 68,
            "dataloader_num_workers": 0,
            "val_batch_size": 1,
            "validation_shuffle": False,
        }
    )
    trainer.config.trainer.total_epochs = 1
    trainer.config.trainer.total_training_steps = 852
    trainer.config.actor_rollout_ref = {"actor": {"optim": {"total_training_steps": actor_horizon}}}
    trainer.config.critic = {"optim": {"total_training_steps": critic_horizon}}
    trainer.parameter_sync_step = parameter_sync_step
    trainer.tokenizer = None
    trainer.processor = None
    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", side_effect=[range(57936), range(2)]),
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
    ):
        # Exercise the production initialization, including real StatefulDataLoaders.
        trainer._init_dataloader()
    return trainer


@pytest.mark.parametrize("parameter_sync_step", [1, 3])
@pytest.mark.parametrize("horizon", [1704, "${trainer.total_training_steps}"])
def test_dataloader_preserves_explicit_scheduler_horizons(horizon, parameter_sync_step):
    trainer = _init_mixed_dataloader(horizon, 2300, parameter_sync_step)
    expected = 1704 if horizon == 1704 else 852
    assert len(trainer.train_dataloader) == trainer.steps_per_epoch == trainer.total_training_steps == 852
    assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == expected
    assert trainer.config.critic.optim.total_training_steps == 2300


@pytest.mark.parametrize("horizon", [-1, None])
@pytest.mark.parametrize("parameter_sync_step", [1, 3])
def test_dataloader_infers_unset_horizons_in_local_updates(horizon, parameter_sync_step):
    trainer = _init_mixed_dataloader(horizon, horizon, parameter_sync_step)
    assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == 852 * parameter_sync_step
    assert trainer.config.critic.optim.total_training_steps == 852 * parameter_sync_step


@pytest.mark.parametrize("path", ["actor_rollout_ref.actor.optim", "critic.optim"])
@pytest.mark.parametrize("horizon", [0, -2, True, 1704.5, "1704"])
def test_dataloader_rejects_invalid_scheduler_horizons(path, horizon):
    args = {"actor_horizon" if path.startswith("actor") else "critic_horizon": horizon}
    with pytest.raises(ValueError, match=path + r"\.total_training_steps"):
        _init_mixed_dataloader(**args)


def test_mixed_runtime_scheduler_keeps_x4_learning_rate_at_step_852():
    import torch

    from verl.utils.torch_functional import get_cosine_schedule_with_warmup

    trainer = _init_mixed_dataloader(1704)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2.4e-6)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=trainer.config.actor_rollout_ref.actor.optim.total_training_steps,
        min_lr_ratio=0.1,
    )
    for _ in range(852):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(1.32e-6)


def test_builtin_filter_groups_warns_when_total_generation_limit_is_configured():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_num_gen_batches": 10})

    with patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning:
        trainer._build_replay_buffer()

    warning.assert_called_once_with(
        "algorithm.filter_groups.max_num_gen_batches=%s is ignored by the built-in V1 ReplayBuffer; "
        "use max_inflight_gen_batches to bound concurrent Sync DAPO generation.",
        10,
    )


@pytest.mark.parametrize("val_before_train", [False, True])
def test_val_only_never_enters_training_when_pretraining_validation_is_disabled(val_before_train):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "val_only": True,
                "val_before_train": val_before_train,
                "project_name": "eval",
                "experiment_name": "val_only",
                "logger": [],
            },
        }
    )
    trainer.global_steps = 0
    trainer.on_validate_begin = Mock()
    trainer.on_validate_end = Mock()
    trainer._validate = Mock(return_value={"val-core/test/wer": 0.1})
    trainer._shutdown_dump_executor = Mock()
    trainer.on_train_begin = Mock(side_effect=AssertionError("Evaluation must not enter training"))
    trainer.step = Mock(side_effect=AssertionError("Evaluation must not run an optimizer step"))
    manager = object()

    with (
        patch("verl.trainer.ppo.v1.trainer_base.SkipManager.init"),
        patch("verl.trainer.ppo.v1.trainer_base.Tracking"),
        patch("verl.trainer.ppo.v1.trainer_base.ValidationGenerationsLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.DapoFilteredRewardTableLogger"),
    ):
        trainer.fit(manager)

    assert trainer.agent_loop_manager is manager
    trainer.on_validate_begin.assert_called_once_with()
    trainer._validate.assert_called_once_with()
    trainer.on_validate_end.assert_called_once_with()
    trainer.logger.log.assert_called_once_with(data={"val-core/test/wer": 0.1}, step=0)
    trainer._shutdown_dump_executor.assert_called_once_with()
    trainer.on_train_begin.assert_not_called()
    trainer.step.assert_not_called()
    assert trainer.global_steps == 0
