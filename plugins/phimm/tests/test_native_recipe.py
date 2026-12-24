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
"""Exercise native Hydra overrides and the raw-row data path without a GPU stack."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf, open_dict


@pytest.fixture
def compose_recipe():
    import recipe.phimm

    directory = Path(recipe.phimm.__file__).parent / "config/v2611_dev"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)

    def load(kind="main", overrides=(), name=None):
        name = name or ("remax_main_base3a_2611r2" if kind == "main" else "eval_openfull_zip")
        with initialize_config_dir(config_dir=str(directory / kind), version_base=None):
            return compose(config_name=name, overrides=list(overrides))

    return load


def test_full_oss_m1_routes_every_original_mix_source_to_a_scorer(compose_recipe):
    from recipe.phimm.agentic.scoring import score_response
    from recipe.phimm.data.prompts import get_task_output

    config = compose_recipe(kind="opd2b", name="full_oss_m1_l1")
    sources = {item.name for group in config.data.mix for item in group.datasource}
    assert len(sources) == 9
    for source in sources:
        language, text = ("Chinese", "你好世界") if source == "aishell1_train_top10k" else ("English", "hello world")
        output = get_task_output("verb", language=language, text=text)
        row = {"data_source": source, "reward_model": {"ground_truth": output}, "extra_info": {"language": language}}
        result = score_response(config, row, [output])
        assert "score" in result, source


P3A_ENV = ("VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES", "VERL_FUSE_OLD_LOG_PROB_REF", "ASR_PREPROCESS_CACHE")
L1_TARGET_MODULES = "model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|out_proj).*"


def assert_p3a_speed_defaults(config, *, merge=True):
    """The P3-A speed settings with L1 LoRA targets and the expected merge mode."""
    rollout = config.actor_rollout_ref.rollout
    assert config.actor_rollout_ref.model.lora.merge is merge
    assert config.actor_rollout_ref.model.target_modules == L1_TARGET_MODULES
    assert config.actor_rollout_ref.actor.fsdp_config.param_offload is False
    assert config.actor_rollout_ref.actor.fsdp_config.optimizer_offload is False
    assert config.actor_rollout_ref.ref.fsdp_config.param_offload is False
    assert rollout.max_num_seqs == 128
    assert rollout.max_num_batched_tokens == 32 * config.data.max_model_length
    assert rollout.engine_kwargs.vllm.compilation_config.mode == 3
    assert config.data.val_batch_size == 512
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    for key in P3A_ENV:
        assert env[key] == "1" and isinstance(env[key], str)


@pytest.mark.parametrize(
    "name",
    [
        "remax_2611s3a_org_sc23_v2d_eurs",
        "remax_2611s3a_org_sc23_v2d_eurs_segcf",
        "remax_2611s3a_eur_changed_euros",
        "remax_2611s3a_org_sc23_v4",
    ],
)
def test_gspo_base_recipes_inherit_optimized_speed_settings(compose_recipe, name):
    config = compose_recipe(kind="earnings/prompt_ctx", name=name)
    assert_p3a_speed_defaults(config)
    assert config.actor_rollout_ref.model.lora_rank == 320


def test_opt_base_adds_only_p3a_speed_settings(compose_recipe):
    base = compose_recipe(kind=".", name="base")
    optimized = compose_recipe(kind=".", name="opt_base")
    assert_p3a_speed_defaults(optimized)
    assert base.actor_rollout_ref.model.target_modules == (
        "model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*"
    )
    for config in (base, optimized):
        rollout = config.actor_rollout_ref
        rollout.model.lora.merge = None
        rollout.model.target_modules = None
        rollout.actor.fsdp_config.param_offload = rollout.actor.fsdp_config.optimizer_offload = None
        rollout.ref.fsdp_config.param_offload = None
        rollout.rollout.max_num_seqs = rollout.rollout.max_num_batched_tokens = None
        rollout.rollout.engine_kwargs.vllm.compilation_config.mode = None
        config.data.val_batch_size = None
        with open_dict(config):
            for key in P3A_ENV:
                config.ray_kwargs.ray_init.runtime_env.env_vars.pop(key, None)
    assert OmegaConf.to_container(optimized) == OmegaConf.to_container(base)


def test_eurs_fast_recipe_preserves_p3a_settings(compose_recipe):
    name = "remax_2611s3a_org_sc23_v2d_eurs"
    baseline = compose_recipe(kind="earnings/prompt_ctx", name=name)
    assert_p3a_speed_defaults(baseline)
    assert baseline.actor_rollout_ref.rollout.max_num_batched_tokens == 155648
    assert "concurrent_greedy_baseline" not in baseline.asr
    assert baseline.trainer.test_freq == 200
    fast = compose_recipe(kind="earnings/prompt_ctx", name=name + "_fast")
    assert_p3a_speed_defaults(fast)
    assert fast.trainer.experiment_name == name + "_fast"
    assert fast.trainer.test_freq == 400
    normalized = OmegaConf.create(OmegaConf.to_container(fast))
    expected = OmegaConf.create(OmegaConf.to_container(baseline))
    for key in (
        "trainer.experiment_name",
        "trainer.test_freq",
    ):
        OmegaConf.update(normalized, key, OmegaConf.select(expected, key))
    assert OmegaConf.to_container(normalized, resolve=True) == OmegaConf.to_container(expected, resolve=True)


def assert_original_speed_defaults(config):
    rollout = config.actor_rollout_ref.rollout
    assert config.actor_rollout_ref.model.lora.merge is False
    assert config.actor_rollout_ref.actor.fsdp_config.param_offload is True
    assert config.actor_rollout_ref.actor.fsdp_config.optimizer_offload is True
    assert config.actor_rollout_ref.ref.fsdp_config.param_offload is True
    assert rollout.max_num_seqs == 32
    assert rollout.engine_kwargs.vllm.compilation_config.mode == 0
    assert config.data.val_batch_size == 256
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    assert not any(key in env for key in P3A_ENV)


def test_shared_base_keeps_original_speed_settings(compose_recipe):
    assert_original_speed_defaults(compose_recipe())


@pytest.mark.parametrize("no_context", [False, True])
def test_segcf_recipes_only_change_credit_context_budget_and_topology(compose_recipe, no_context):
    from recipe.phimm.agentic.context_prompt import context_options, context_source

    name = "remax_2611s3a_org_sc23_v2d_eurs"
    baseline = compose_recipe(kind="earnings/prompt_ctx", name=name)
    candidate = compose_recipe(kind="earnings/prompt_ctx", name=name + "_segcf" + ("_noctx" if no_context else ""))
    expected = OmegaConf.merge(
        baseline,
        {
            "asr": {"segment_cf": {"enable": True, "beta": 0.5}, "expected_training_steps": 1367},
            "trainer": {
                "total_epochs": 1,
                "total_training_steps": 1367,
                "nnodes": 1,
                "experiment_name": candidate.trainer.experiment_name,
            },
        },
    )
    if no_context:
        expected.asr.context_aware.training_source = "none"
    assert OmegaConf.to_container(candidate, resolve=True) == OmegaConf.to_container(expected, resolve=True)
    assert candidate.data.train_batch_size == baseline.data.train_batch_size == 128
    assert candidate.trainer.n_gpus_per_node == 8
    assert candidate.actor_rollout_ref.actor.optim.lr == 2.4e-6
    assert candidate.actor_rollout_ref.actor.optim.lr_scheduler_type == "constant"
    context = context_options(candidate.asr)
    assert context_source(context, training=False, global_steps=0) == "generated"
    assert context_source(context, training=True, global_steps=0) == ("none" if no_context else "generated")


def test_counterfactual_credit_has_native_overrides_and_defaults_off(compose_recipe):
    assert compose_recipe().asr.segment_cf.enable is False
    assert compose_recipe().asr.segment_cf.alpha == 1.0
    config = compose_recipe(
        overrides=["asr.segment_cf.enable=true", "asr.segment_cf.alpha=0.5", "asr.segment_cf.beta=0.25"]
    )
    assert config.asr.segment_cf.enable is True
    assert config.asr.segment_cf.alpha == 0.5
    assert config.asr.segment_cf.beta == 0.25


@pytest.mark.parametrize("mode", ["text", "bias"])
@pytest.mark.parametrize("window", [1, 3, 1000])
def test_context_response_window_supports_native_overrides(compose_recipe, mode, window):
    config = compose_recipe(overrides=[f"asr.context_aware.mode={mode}", f"asr.context_aware.max_history={window}"])
    assert config.asr.context_aware.mode == mode
    assert config.asr.context_aware.max_history == window


def test_context_defaults_to_one_previous_text_response(compose_recipe):
    config = compose_recipe()
    assert config.asr.context_aware.mode == "text"
    assert config.asr.context_aware.max_history == 1
    assert config.asr.context_aware.max_terms == -1
    assert config.asr.context_aware.chain_size == -1
    assert config.asr.context_aware.validation_source is None


@pytest.mark.parametrize("kind", ["main", "eval"])
def test_generated_chain_size_supports_native_override(compose_recipe, kind):
    config = compose_recipe(kind=kind, overrides=["asr.context_aware.chain_size=3"])
    assert config.asr.context_aware.chain_size == 3


@pytest.mark.parametrize(
    "source",
    ["null", "none", "reference", "generated", "[{start_step:1,source:null},{start_step:201,source:reference}]"],
)
def test_validation_source_supports_native_overrides(compose_recipe, source):
    from recipe.phimm.agentic.context_prompt import context_source

    config = compose_recipe(
        overrides=["asr.context_aware.enable=true", f"asr.context_aware.validation_source={source}"]
    )
    expected = "none" if source in ("null", "none") else "reference" if source.startswith("[") else source
    assert context_source(config.asr.context_aware, training=False, global_steps=201) == expected


@pytest.mark.parametrize(
    "name,expected_val_source",
    [
        ("eval_openlong_context_zip", "generated"),
        ("eval_enus_eer_prompt_h1", "generated"),
        ("eval_enus_eer_prompt_off", "none"),
        ("eval_openlong_reference_context_zip", "reference"),
    ],
)
def test_context_eval_presets_select_intended_validation_source(compose_recipe, name, expected_val_source):
    from recipe.phimm.agentic.context_prompt import context_options, context_source

    config = compose_recipe(
        kind="eval",
        name=name,
        overrides=["trainer.experiment_name=eval-ctx", "actor_rollout_ref.model.path=/models/merged"],
    )
    assert context_source(context_options(config.asr), training=False, global_steps=0) == expected_val_source


@pytest.mark.parametrize(
    "name,expected_enabled",
    [
        ("remax_earnings_short_contiguous23_mix_context", True),
        ("remax_earnings_short_contiguous23_mix_no_context", False),
        ("remax_earnings_short_contiguous23_sc_mix_context", True),
        ("remax_earnings_short_contiguous23_sc_mix_no_context", False),
        ("remax_earnings_short_contiguous23_sc_fl_mix_no_context", False),
    ],
)
def test_earnings_mix_configs_keep_structured_context_options(compose_recipe, name, expected_enabled):
    config = compose_recipe(kind="earnings", name=name)
    OmegaConf.resolve(config)
    assert config.asr.context_aware.enable is expected_enabled
    assert config.asr.context_aware.mode == "text"


@pytest.mark.parametrize("mode", ["text", "bias"])
def test_two_response_presets_preserve_contiguous23_training(compose_recipe, mode):
    base = compose_recipe(kind="earnings", name="prompt_ctx/remax_earnings_short_contiguous23_full_bias")
    name = f"remax_earnings_short_contiguous23_{mode}_history2"
    config = compose_recipe(kind="earnings", name=f"prompt_ctx/{name}")
    assert config.data == base.data
    assert config.asr.context_aware.mode == mode
    assert config.asr.context_aware.max_history == 2
    assert config.trainer.experiment_name == name


def test_five_segment_text_preset_matches_unique_window_budget(compose_recipe):
    name = "remax_earnings_short_contiguous5_text_history4"
    config = compose_recipe(kind="earnings", name=f"prompt_ctx/{name}")
    OmegaConf.resolve(config)
    assert config.asr.context_aware.enable
    assert config.asr.context_aware.mode == "text"
    assert config.asr.context_aware.max_history == 4
    assert config.trainer.experiment_name == name
    assert all("earnings_short_contiguous5_" in source.jsonl_paths for source in config.data.train_data)
    samples = sum(source.sample for source in config.data.mix[0].datasource)
    assert samples == config.asr.expected_training_rows == 24520
    steps = samples // config.data.train_batch_size * config.trainer.total_epochs
    assert steps == config.trainer.total_training_steps == config.asr.expected_training_steps == 382
    assert config.data.max_prompt_length == 4096
    assert config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == config.data.max_model_length
    assert config.actor_rollout_ref.ref.log_prob_max_token_len_per_gpu == config.data.max_model_length


def test_contig5_schedule_uses_reference_ready_data_and_reaches_all_phases(compose_recipe):
    from recipe.phimm.agentic.context_prompt import context_source

    name = "remax_contig5_text_h4_lr2x_context_schedule_openlong_reference"
    config = compose_recipe(kind="earnings", name=f"prompt_ctx/{name}")
    base = compose_recipe(kind="earnings", name="prompt_ctx/remax_earnings_short_contiguous5_text_history4")
    OmegaConf.resolve(config)
    assert config.actor_rollout_ref.actor.optim.lr == 2 * base.actor_rollout_ref.actor.optim.lr
    assert config.asr.context_aware.enable
    assert config.asr.context_aware.mode == "text"
    assert config.asr.context_aware.max_history == 4
    assert config.data.mix == base.data.mix
    assert config.data.max_prompt_length == 4096
    assert len(config.data.train_data) == 5
    for source in config.data.train_data:
        assert "earnings_short_contiguous5_reference_text_v2" in source.jsonl_paths
        assert "segment_reference_texts" in source.post_process.verl_format.extra_keys
    assert {source.post_process.add_field.fields.data_source for source in config.data.val_data[0]} == {
        "earnings21",
        "earnings22",
        "coraal",
    }
    for source in config.data.val_data[0]:
        assert "OpenLong_reference_text_consensus_v2" in source.jsonl_paths
        assert "segment_reference_texts" in source.post_process.verl_format.extra_keys
    for step, expected in [
        (1, "none"),
        (399, "none"),
        (400, "reference"),
        (799, "reference"),
        (800, "generated"),
        (1200, "generated"),
    ]:
        assert context_source(config.asr.context_aware, training=True, global_steps=step) == expected
        assert context_source(config.asr.context_aware, training=False, global_steps=step) == "reference"
    assert context_source(config.asr.context_aware, training=False, global_steps=0) == "reference"
    assert config.trainer.total_epochs == 7
    assert config.trainer.total_training_steps == config.asr.expected_training_steps == 1200
    assert config.asr.expected_training_rows == 24520
    assert 24520 // config.data.train_batch_size * config.trainer.total_epochs >= 1200
    assert config.trainer.save_freq == 100
    assert config.trainer.test_freq == 400


@pytest.mark.parametrize(
    ("name", "mode", "max_history"),
    [
        ("prompt_ctx/remax_earnings_short_random_merge23_prev_bias", "bias", 1),
        ("prompt_ctx/remax_earnings_short_random_merge23_prev_bias_unfiltered", "bias", 1),
        ("prompt_ctx/remax_earnings_short_random_merge23_full_bias", "bias", 1000),
        ("prompt_ctx/remax_earnings_short_contiguous23_full_bias", "bias", 1000),
        ("long/remax_earnings_short_contiguous10m_text_h4", "text", 4),
        ("long/remax_earnings_short_contiguous_full_text_h4", "text", 4),
        ("long/remax_earnings_long_svad30_text_h4", "text", 4),
    ],
)
def test_context_presets_use_explicit_response_windows(compose_recipe, name, mode, max_history):
    config = compose_recipe(kind="earnings", name=name)
    assert config.asr.context_aware.enable
    assert config.asr.context_aware.mode == mode
    assert config.asr.context_aware.max_history == max_history


@pytest.mark.parametrize("context", [True, False])
def test_fl_earnings_training_sources_have_registered_scorers(compose_recipe, context):
    suffix = "context" if context else "no_context"
    config = compose_recipe(kind="earnings", name=f"remax_fl_earnings_short_random_merge23_x4_{suffix}")
    OmegaConf.resolve(config)
    sources = {source.post_process.add_field.fields.data_source for group in config.data.train_data for source in group}
    assert "quartr_fl_segments" in sources
    for source in sources:
        scorer = config.reward_map.get(source, source)
        assert scorer in config.rewards, f"No scorer for {source!r}"
    assert config.asr.context_aware.enable is context


def test_context_openlong_preserves_full_suite_and_evaluation_settings(compose_recipe):
    overrides = ["actor_rollout_ref.model.path=/models/sft38000", "trainer.experiment_name=context-test"]
    base = compose_recipe(kind="eval", name="eval_openlong_zip", overrides=overrides)
    config = compose_recipe(kind="eval", name="eval_openlong_context_zip", overrides=overrides)
    OmegaConf.resolve(config)
    assert config.data.val_data == base.data.val_data
    assert len(config.data.val_data[0]) == 3
    assert all(source.val_batch_size == -1 for source in config.data.val_data[0])
    assert config.trainer.val_only and config.trainer.resume_mode == "disable"
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert config.asr.context_aware.enable and not base.asr.context_aware.enable
    assert config.actor_rollout_ref.rollout.prompt_length == 2048
    assert config.data.max_model_length == 2816


def test_context_training_preserves_recipe_and_enables_ordered_segments(compose_recipe):
    base = compose_recipe()
    config = compose_recipe(overrides=["+asr_training=context_aware", "trainer.experiment_name=context-train"])
    OmegaConf.resolve(config)
    assert config.asr.context_aware.enable and not base.asr.context_aware.enable
    assert list(config.offline_data.random_segment.segment_count) == [1, 2]
    assert config.offline_data.random_segment.segment_len is None
    assert config.data.max_audio_dur is None
    assert config.actor_rollout_ref.rollout.prompt_length == 2048
    assert config.data.max_model_length == 2816
    assert not config.trainer.val_only
    for field in ("train_data", "val_data", "mix", "train_batch_size"):
        assert config.data[field] == base.data[field]
    assert config.rewards == base.rewards
    assert config.reward_map == base.reward_map
    assert config.algorithm == base.algorithm
    assert config.trainer.default_hdfs_dir.endswith("/context-train")


@pytest.mark.parametrize("tag, mode, bounds", [("sc", "segment_count", [1, 2]), ("sl", "segment_len", [5, 30])])
def test_base3a_segment_variants_inherit_training_and_validation(compose_recipe, tag, mode, bounds):
    import recipe.phimm
    from recipe.phimm.agentic.dataset import _flatten_data_confs
    from recipe.phimm.utils.offline_data import active_audio_transforms

    base = compose_recipe()
    name = f"remax_main_base3a_2611r2_{tag}"
    config = compose_recipe(kind="rand_segment", name=name)
    OmegaConf.resolve(config)
    registry_path = Path(recipe.phimm.__file__).parent / "config/data/train_data/offline_audio/preparation.json"
    registry = json.loads(registry_path.read_text())
    preparation = next(entry for entry in registry["configs"] if entry["name"] == name)
    other_mode = "segment_len" if mode == "segment_count" else "segment_count"
    assert preparation["options"][mode] == bounds
    assert preparation["options"][other_mode] is None
    assert preparation["options"]["seed"] == 42
    assert not active_audio_transforms(config)
    assert "offline_data" not in config
    sources = list(_flatten_data_confs(config.data.train_data))
    assert [source.jsonl_paths for source in sources] == [
        registry["tasks"][task]["uri"] for task in preparation["tasks"]
    ]
    assert all(not source.get("pre_process") for source in sources)
    assert config.data.max_audio_dur is None
    for field in ("val_data", "mix", "train_batch_size"):
        assert config.data[field] == base.data[field]
    assert config.rewards == base.rewards
    assert config.reward_map == base.reward_map
    assert config.actor_rollout_ref.model.path == base.actor_rollout_ref.model.path
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode == 0
    assert config.asr.expected_training_rows == base.asr.expected_training_rows == 55664
    assert config.asr.expected_training_steps == base.asr.expected_training_steps == 868
    assert config.trainer.experiment_name == name
    assert config.trainer.default_hdfs_dir.endswith(f"/{name}")


def test_base3a_async_inherits_base_except_trainer(compose_recipe):
    base = compose_recipe()
    name = "remax_main_base3a_2611r2_async"
    config = compose_recipe(kind="async", name=name)
    assert config.trainer.use_v1
    assert config.trainer.v1.trainer_mode == "colocate_async"
    assert config.trainer.v1.trainer_class == "recipe.phimm.agentic.trainer.ASRTrainerColocateAsync"
    assert config.trainer.v1.colocate_async.num_warmup_batches == 1
    assert config.asr.colocate_queue_on_driver
    assert config.trainer.nnodes == base.trainer.nnodes == 2
    assert config.trainer.experiment_name == name
    assert config.trainer.default_hdfs_dir.endswith(f"/{name}")
    assert config.trainer.default_local_dir.endswith(f"/{name}")
    base.trainer.experiment_name = name
    base.trainer.v1.trainer_mode = "colocate_async"
    base.trainer.v1.trainer_class = "recipe.phimm.agentic.trainer.ASRTrainerColocateAsync"
    with open_dict(base.asr):
        base.asr.colocate_queue_on_driver = True
    assert OmegaConf.to_container(config, resolve=True) == OmegaConf.to_container(base, resolve=True)


def test_native_overrides_propagate_from_any_working_directory(compose_recipe, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = compose_recipe(
        overrides=[
            "trainer.project_name=test-project",
            "trainer.experiment_name=test-run",
            "actor_rollout_ref.model.path=/models/audio",
            "actor_rollout_ref.model.lora_rank=16",
            "data.train_batch_size=64",
            "data.max_prompt_length=512",
            "data.max_response_length=256",
            "actor_rollout_ref.rollout.n=2",
            "actor_rollout_ref.rollout.seed=7",
        ]
    )
    OmegaConf.resolve(config)
    actor = config.actor_rollout_ref
    assert actor.actor._target_ == "verl.workers.config.FSDPActorConfig"
    assert actor.rollout._target_ == "verl.workers.config.RolloutConfig"
    assert actor.actor.ppo_mini_batch_size == config.data.gen_batch_size == 64
    assert actor.actor.rollout_n == actor.ref.rollout_n == 2
    assert actor.rollout.prompt_length == 512
    assert actor.rollout.response_length == 256
    assert actor.rollout.max_num_batched_tokens == 32 * (512 + 256)
    assert actor.model.lora_alpha == 32
    assert actor.rollout.engine_kwargs.vllm.seed == 7
    assert actor.rollout.engine_kwargs.vllm.compilation_config.mode == 0
    assert actor.rollout.trace.experiment_name == "test-run"
    assert actor.rollout.prometheus.served_model_name == "/models/audio"
    assert config.trainer.default_hdfs_dir.endswith("/test-project/test-run")
    assert config.asr.validation_remote_dir == config.trainer.default_hdfs_dir + "/val_data_gen"
    assert config.trainer.validation_data_dir == config.trainer.default_local_dir + "/val_data_gen"
    assert "source_only_keys" not in config.asr


def test_native_schema_rejects_legacy_and_misspelled_settings(compose_recipe):
    for override in ("actor_rollout_ref.actor.tis_imp_ratio_cap=8", "trainer.save_frequence=20"):
        with pytest.raises(ConfigCompositionException):
            compose_recipe(overrides=[override])


def test_evaluation_composes_native_base_without_training_manifests(compose_recipe):
    config = compose_recipe(
        "eval",
        [
            "trainer.experiment_name=eval-test",
            "actor_rollout_ref.model.path=/models/merged",
            "trainer.nnodes=3",
        ],
    )
    OmegaConf.resolve(config)
    assert config.trainer.val_only
    assert config.trainer.resume_mode == "disable"
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode == 0
    assert "mix" not in config.data
    assert "val_reward" not in config
    assert "expected_training_steps" not in config.asr
    assert config.data.val_batch_size == 768
    assert config.data.train_data == config.data.val_data
    configs = [item for group in config.data.val_data for item in (group if OmegaConf.is_list(group) else [group])]
    assert len(configs) == 34  # includes hy_fleurs, hy_mcv and ur_fleurs; LibriSpeech removed 2026-12-17
    sources = {item.post_process.add_field.fields.data_source for item in configs}
    assert {"eslo_telephony_fr", "accueil_ubs_fr", "ls_clean", "ls_other"}.isdisjoint(sources)
    assert {"zh_fleurs", "zh_aishell1", "vi_fleurs", "vi_mcv", "hy_fleurs", "hy_mcv", "ur_fleurs"} <= sources
    for source in sources:
        scorer = config.reward_map.get(source, source)
        assert scorer.startswith("val_"), source
        assert scorer in config.rewards, source


def test_evaluation_requires_explicit_model_and_experiment(compose_recipe):
    config = compose_recipe("eval")
    assert config.actor_rollout_ref.model.path is None
    assert config.trainer.experiment_name is None


def test_raw_dataset_mixes_without_loading_audio_or_tokenizing(monkeypatch):
    import datasets

    from recipe.phimm.agentic import dataset

    sources = {
        name: datasets.Dataset.from_list(
            [
                {
                    "data_source": name,
                    "prompt": [{"role": "user", "content": f"{name}-{i}<audio>"}],
                    "extra_info": {"audio_path": f"{name}-{i}"},
                }
                for i in range(4)
            ]
        )
        for name in ("a", "b")
    }
    monkeypatch.setattr(dataset, "create_audio_dataset", lambda name, version: sources[name])
    config = OmegaConf.create(
        {
            "train_files": "train",
            "val_files": "val",
            "version": 2609,
            "shuffle": False,
            "train_batch_size": 2,
            "train_data": [{"name": "a"}, [{"name": "b"}]],
            "val_data": [{"name": "a"}],
            "mix": [
                {
                    "shuffle": True,
                    "datasource": [
                        {"name": "a", "sample": 3, "shuffle": True},
                        {"name": "b", "sample": 2, "shuffle": True},
                    ],
                }
            ],
        }
    )
    # Any dataset-side audio preprocessing/tokenization would fail with these sentinels.
    train = dataset.ASRDataset("train", tokenizer=object(), processor=object(), config=config)
    # Golden order obtained from the integration commit's sampler, before refactoring.
    assert [row["prompt"][0]["content"] for row in train.ds] == [
        "b-2<audio>",
        "a-1<audio>",
        "b-1<audio>",
        "a-2<audio>",
        "a-3<audio>",
    ]
    assert len(train) == 5
    row = train[0]
    assert row["raw_prompt"] == row["prompt"]
    assert row["asr_segments"] == [{}]
    for key, value in train.ds[0].items():
        assert row[key] == value
    assert not row["asr_validate"]
    assert "input_ids" not in row and "multi_modal_inputs" not in row
    val = dataset.ASRDataset("val", tokenizer=object(), config=config, max_samples=2)
    assert len(val) == 2
    assert val[0]["asr_validate"]


def test_jsonl_pipeline_preserves_tags_keywords_prompt_and_ranked_limit(tmp_path):
    from recipe.phimm.data.dataset import create_audio_dataset

    path = tmp_path / "rows.jsonl"
    rows = [
        {"audio_path": "audios/one.flac", "display": "Hello<NE> Morgan Stanley</NE>."},
        {"audio_path": "audios/two.flac", "display": "Second row"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = create_audio_dataset(
        dataset_name="jsonl",
        jsonl_paths=str(path),
        version=2609,
        pre_process={
            "path_map": {"field": "audio_path", "src_part": "audios/", "dst_part": "/local/"},
            "rename_fields": {"mappings": {"text": "display"}},
            "clean_tagged_text": {},
        },
        add_task_info={"style": "verb", "language": "English", "lang_hint": True},
        post_process={
            "input_egs_limit": 1,
            "add_field": {"fields": {"data_source": "earn_fy27"}},
            "verl_format": {"prompt_key": "prompt"},
        },
    )
    assert len(result) == 1
    row = result[0]
    assert row["audio_path"] == "/local/one.flac"
    assert row["data_source"] == "earn_fy27"
    assert row["reward_model"]["ground_truth"] == "Hello Morgan Stanley."
    assert row["extra_info"]["keywords"] == ["Morgan Stanley"]
    assert row["extra_info"]["language"] == "English"
    assert "prefix" not in row["extra_info"]
    assert row["prompt"][0]["role"] == "user"
    assert "<audio>" in row["prompt"][0]["content"]


def test_incomplete_eval_fails_before_initializing_gpu_workers(compose_recipe):
    from recipe.phimm.main_asr_remax import main

    with pytest.raises(ValueError, match="model.path"):
        main.__wrapped__(compose_recipe("eval"))
    with pytest.raises(ValueError, match="experiment_name"):
        main.__wrapped__(compose_recipe("eval", ["actor_rollout_ref.model.path=/models/audio"]))


def test_removed_transform_is_rejected():
    import datasets

    from recipe.phimm.data.dataset import process_ds

    with pytest.raises(ValueError, match="Unsupported Base3a data transforms"):
        process_ds(datasets.Dataset.from_list([{"text": "hello"}]), svad_explode={"enabled": True})


@pytest.mark.parametrize("async_mode", [False, True])
def test_entrypoint_sends_resolved_config_to_fresh_worker(compose_recipe, monkeypatch, tmp_path, async_mode):
    import pickle
    import subprocess
    import sys
    from types import ModuleType

    import ray

    from recipe.phimm.main_asr_remax import main

    received = []
    options = []
    runner_module = ModuleType("verl.trainer.main_ppo")
    runner_module.TaskRunnerV1 = object()

    def run_ppo(config, **kwargs):
        received.append(config)
        options.append(kwargs)

    runner_module.run_ppo = run_ppo
    monkeypatch.setitem(sys.modules, "verl.trainer.main_ppo", runner_module)
    monkeypatch.setenv("VLLM_CUDART_SO_PATH", "/test/libcudart.so.13")
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "10.0.0.1")
    config = compose_recipe(
        kind="async" if async_mode else "main",
        name="remax_main_base3a_2611r2_async" if async_mode else None,
        overrides=[
            "trainer.experiment_name=fresh-worker-test",
            f"trainer.default_local_dir={tmp_path}",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=3",
        ],
    )
    main.__wrapped__(config)
    assert len(received) == 1
    assert received[0].actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu == 6
    if async_mode:
        assert received[0].transfer_queue.backend.SimpleStorage.required_node_resource == "node:10.0.0.1"
        assert options[0]["task_runner_options"] == {"resources": {"node:10.0.0.1": 0.001}}
    else:
        assert "task_runner_options" not in options[0]
    # A new interpreter models Ray's process-local resolver registry. It must
    # resolve the serialized config without importing the recipe entrypoint.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pickle, sys; from omegaconf import OmegaConf; "
            "assert not OmegaConf.has_resolver('eval'); "
            "config = pickle.loads(sys.stdin.buffer.read()); "
            "assert OmegaConf.to_container(config, resolve=True)"
            "['actor_rollout_ref']['ref']['log_prob_micro_batch_size_per_gpu'] == 6",
        ],
        input=pickle.dumps(received[0]),
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize("kind", ["zip", "audio"])
def test_audio_byte_readers_preserve_payload_and_detect_truncation(tmp_path, kind):
    from verl.audio_chunk import read_chunk_audio
    from verl.audio_zip import read_zip_audio

    reader = read_zip_audio if kind == "zip" else read_chunk_audio
    path = tmp_path / f"archive.{kind}"
    path.write_bytes(b"header" + b"encoded audio" + b"next item")
    assert reader(f"{path}!6:13") == b"encoded audio"
    with pytest.raises(EOFError, match="Truncated"):
        reader(f"{path}!6:100")


def test_audio_cache_mapping_preserves_byte_and_time_selectors(monkeypatch, tmp_path):
    from verl import audio_cache

    monkeypatch.setattr(audio_cache, "LOCAL_DATA_ROOT", tmp_path)
    source = "az://orngwus2cresco/data/corpus/audio.zip!128:4096#1.0:2.0"
    assert audio_cache.local_audio_source(source) == f"{tmp_path}/corpus/audio.zip!128:4096#1.0:2.0"


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("window", [100, 512])
def test_sampling_applies_configured_no_repeat_window(compose_recipe, validate, window):
    from recipe.phimm.agentic.sampling import sampling_params_for_row

    # Override validation independently to catch accidental use of the training value.
    field = "validation_no_repeat_ngram_window_size" if validate else "no_repeat_ngram_window_size"
    config = compose_recipe(overrides=[f"actor_rollout_ref.rollout.custom.{field}={window}"])
    original = {"temperature": 0.0 if validate else 1.0}
    params = sampling_params_for_row(config.actor_rollout_ref.rollout, original, validate=validate)
    assert params["extra_args"] == {"ngram_size": 15, "window_size": window}
    assert "ngram_window" not in params["extra_args"]
    assert params["max_tokens"] == (512 if validate else 768)
    assert params["stop"] == ["<|im_end|>"]
    assert "extra_args" not in original


def test_jsonl_loading_reads_updated_manifest_without_dataset_disk_cache(tmp_path, monkeypatch):
    import datasets

    from recipe.phimm.data.dataset import create_audio_dataset

    def forbidden(*args, **kwargs):
        pytest.fail("Dataset disk caching must not be used")

    monkeypatch.setattr(datasets.Dataset, "load_from_disk", forbidden)
    monkeypatch.setattr(datasets.Dataset, "save_to_disk", forbidden)
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"text": "first revision"}) + "\n")
    assert create_audio_dataset(dataset_name="jsonl", jsonl_paths=str(path))[0]["text"] == "first revision"
    path.write_text(json.dumps({"text": "second revision"}) + "\n")
    assert create_audio_dataset(dataset_name="jsonl", jsonl_paths=str(path))[0]["text"] == "second revision"


@pytest.mark.parametrize(
    "kind, name, mode, bounds",
    [
        ("earnings", "remax_earnings_short_sc2", "segment_count", [3, 3]),
        ("earnings", "remax_earnings_short_sc2a", "segment_count", [1, 3]),
        ("earnings", "remax_earnings_short_fl5", "segment_len", [2, 30]),
        ("rand_segment", "remax_main_base3a_2611r2_sc1a", "segment_count", [2, 2]),
        ("async", "remax_main_base3a_2611r2_async_sc_bs64_ppo4", "segment_count", [1, 2]),
    ],
)
def test_merged_segment_recipes_load_their_prepared_partitions(compose_recipe, kind, name, mode, bounds):
    import recipe.phimm
    from recipe.phimm.agentic.dataset import _flatten_data_confs, _prepare_data_confs

    config = compose_recipe(kind=kind, name=name)
    base = (
        compose_recipe(kind="earnings", name="remax_earnings_short_baseline")
        if kind == "earnings"
        else compose_recipe()
    )
    OmegaConf.resolve(config)
    registry_path = Path(recipe.phimm.__file__).parent / "config/data/train_data/offline_audio/preparation.json"
    registry = json.loads(registry_path.read_text())
    preparation = next(entry for entry in registry["configs"] if entry["name"] == name)
    assert preparation["options"][mode] == bounds
    assert not preparation["options"]["even_split"]
    if name.endswith("fl5"):
        assert preparation["options"]["min_segments"] == 2
    assert "offline_data" not in config
    assert config.data.get("random_segment") is None
    assert config.data.get("random_merge") is None
    sources = _prepare_data_confs(config.data, is_train=True)
    assert [source["jsonl_paths"] for source in sources] == [
        registry["tasks"][task]["uri"] for task in preparation["tasks"]
    ]
    assert all(not source.get("pre_process") for source in sources)
    assert all(registry["tasks"][task]["remote_readback_verified"] for task in preparation["tasks"])
    assert config.data.mix == base.data.mix
    assert config.data.val_data == base.data.val_data
    assert len(sources) == len(list(_flatten_data_confs(base.data.train_data)))
    assert config.data.max_audio_dur is None


MIXED_FT_OPT = "remax_v2s3a_v4_ab_eur_fisher_mixed_ft_opt"
MIXED_1200 = "az://orngwus2cresco/data/boren/outputs/v2611/remax_v2s3a_v4_ab_eur_fisher_mixed/global_step_1200/qwen_hf/"


@pytest.mark.parametrize(
    "suffix,rank,merge",
    [
        ("", 320, True),
        ("_r512", 512, True),
        ("_r320_merge", 320, True),
        ("_r640_merge", 640, True),
        ("_r1280_merge", 1280, True),
        ("_full_dec", 0, True),
    ],
)
def test_mixed_ft_opt_arms_change_only_parameter_scope(compose_recipe, suffix, rank, merge):
    control = compose_recipe(kind="v2_release", name=MIXED_FT_OPT)
    arm = compose_recipe(kind="v2_release", name=MIXED_FT_OPT + suffix)
    model = arm.actor_rollout_ref.model
    assert model.path == MIXED_1200
    assert arm.trainer.resume_from_path is None
    assert arm.trainer.total_training_steps == arm.asr.expected_training_steps == 512
    assert arm.trainer.val_before_train is True and arm.trainer.test_freq == arm.trainer.save_freq == 100
    assert model.lora_rank == rank
    if rank:
        assert model.lora_alpha == 2 * rank
    assert arm.trainer.nnodes == 2 and arm.trainer.n_gpus_per_node == 8
    assert arm.data.train_batch_size == 128 and arm.actor_rollout_ref.rollout.n == 16
    rollout = arm.actor_rollout_ref.rollout
    assert arm.actor_rollout_ref.actor.fsdp_config.param_offload is False
    assert arm.actor_rollout_ref.actor.fsdp_config.optimizer_offload is False
    assert arm.actor_rollout_ref.ref.fsdp_config.param_offload is False
    assert rollout.max_num_seqs == 128
    assert rollout.max_num_batched_tokens == 32 * arm.data.max_model_length
    assert rollout.engine_kwargs.vllm.compilation_config.mode == 3
    assert arm.data.val_batch_size == 512
    for key in P3A_ENV:
        assert arm.ray_kwargs.ray_init.runtime_env.env_vars[key] == "1"
    assert model.lora.merge is merge
    assert model.target_modules == L1_TARGET_MODULES

    # Everything outside the parameter scope matches the r320 control (run names and paths aside).
    allowed = {
        "actor_rollout_ref.model.lora_rank",
        "actor_rollout_ref.model.lora_alpha",
        "actor_rollout_ref.model.lora.merge",
    }
    if suffix == "_full_dec":
        assert model.freeze_modules == ["model\\.embed_tokens", "lm_head"]
        assert arm.actor_rollout_ref.actor.fsdp_config.defer_grad_sync is False
        assert arm.actor_rollout_ref.actor.optim.lr == 2.4e-7
        assert arm.actor_rollout_ref.actor.optim.lr_warmup_steps == 30
        assert rollout.gpu_memory_utilization == 0.85
        assert arm.trainer.max_actor_ckpt_to_keep == 2
        allowed |= {
            "actor_rollout_ref.model.freeze_modules",
            "actor_rollout_ref.actor.fsdp_config.defer_grad_sync",
            "actor_rollout_ref.actor.optim.lr",
            "actor_rollout_ref.actor.optim.lr_warmup_steps",
            "actor_rollout_ref.rollout.gpu_memory_utilization",
            "trainer.max_actor_ckpt_to_keep",
        }
    else:
        assert arm.actor_rollout_ref.actor.fsdp_config.defer_grad_sync is True

    def flatten(node, prefix=""):
        if isinstance(node, dict):
            items = {}
            for key, value in node.items():
                items.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
            return items
        return {prefix: node}

    expected = flatten(OmegaConf.to_container(control, resolve=True))
    actual = flatten(OmegaConf.to_container(arm, resolve=True))
    names = (control.trainer.experiment_name, arm.trainer.experiment_name)
    differing = {
        key
        for key in expected.keys() | actual.keys()
        if expected.get(key) != actual.get(key) and not any(name in str(actual.get(key)) for name in names[1:])
    }
    assert differing <= allowed, sorted(differing - allowed)


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        items = {}
        for key, value in node.items():
            items.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
        return items
    return {prefix: node}


OPT_SPEED_KEYS = {
    "actor_rollout_ref.model.lora.merge",
    "actor_rollout_ref.model.target_modules",
    "actor_rollout_ref.actor.fsdp_config.param_offload",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload",
    "actor_rollout_ref.ref.fsdp_config.param_offload",
    "actor_rollout_ref.rollout.max_num_seqs",
    "actor_rollout_ref.rollout.max_num_batched_tokens",
    "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode",
    "data.val_batch_size",
    *(f"ray_kwargs.ray_init.runtime_env.env_vars.{key}" for key in P3A_ENV),
}


def test_opt_base_and_mixed_ft_opt_share_the_opt_speed_overlay():
    """Both files list the same overlay, so a fix to opt_speed.yaml reaches opt_base and the fine-tunes."""
    import yaml

    import recipe.phimm

    root = Path(recipe.phimm.__file__).parent / "config/v2611_dev"
    opt_base = yaml.safe_load((root / "opt_base.yaml").read_text())
    fine_tune = yaml.safe_load((root / f"v2_release/{MIXED_FT_OPT}.yaml").read_text())
    assert opt_base["defaults"] == ["/v2611_dev/base@_global_", "/v2611_dev/opt_speed@_global_", "_self_"]
    assert set(opt_base) == {"defaults"}
    assert fine_tune["defaults"] == [
        "remax_v2s3a_v4_ab_eur_fisher_mixed@_global_",
        "/v2611_dev/opt_speed@_global_",
        "_self_",
    ]
    overlay = _flatten(yaml.safe_load((root / "opt_speed.yaml").read_text()))
    assert set(overlay) == OPT_SPEED_KEYS
    assert overlay["actor_rollout_ref.model.lora.merge"] is True
    assert overlay["actor_rollout_ref.model.target_modules"] == L1_TARGET_MODULES
    # The fine-tune restates none of the overlay's keys, so the overlay alone decides them.
    assert not OPT_SPEED_KEYS & set(_flatten(fine_tune))


def test_mixed_ft_opt_control_differs_from_mixed_only_by_whitelist(compose_recipe):
    mixed = compose_recipe(kind="v2_release", name="remax_v2s3a_v4_ab_eur_fisher_mixed")
    opt_base = compose_recipe(kind=".", name="opt_base")
    control = compose_recipe(kind="v2_release", name=MIXED_FT_OPT)
    before = _flatten(OmegaConf.to_container(mixed, resolve=True))
    after = _flatten(OmegaConf.to_container(control, resolve=True))
    speed = _flatten(OmegaConf.to_container(opt_base, resolve=True))
    whitelist = OPT_SPEED_KEYS | {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.prometheus.served_model_name",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "trainer.total_training_steps",
        "asr.expected_training_steps",
        "trainer.test_freq",
        "trainer.val_at_end",
        "trainer.val_before_train",
        "trainer.nnodes",
    }
    name = control.trainer.experiment_name
    differing = {
        key
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key) and name not in str(after.get(key))
    }
    assert differing <= whitelist, sorted(differing - whitelist)
    # Speed settings equal opt_base's; the batched-token budget is the same formula at mixed's length.
    for key in OPT_SPEED_KEYS - {"actor_rollout_ref.rollout.max_num_batched_tokens"}:
        assert after[key] == speed[key], key
    assert after["actor_rollout_ref.rollout.max_num_batched_tokens"] == 32 * control.data.max_model_length
    # Training data, rewards, sampling and optimizer shape stay mixed's.
    for key in ("data.train_batch_size", "actor_rollout_ref.rollout.n", "actor_rollout_ref.actor.optim.lr"):
        assert after[key] == before[key]
    assert control.data.mix == mixed.data.mix and control.rewards == mixed.rewards
    assert control.reward_map == mixed.reward_map


def test_full_dec_reference_runtime_uses_cpu_offload_policy(compose_recipe):
    """Accepted difference: the forward-only reference is CPU-offloaded whatever ref.param_offload says."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    arm = compose_recipe(kind="v2_release", name=MIXED_FT_OPT + "_full_dec")
    policies = {}
    for role in ("ref", "actor"):
        engine_config = omega_conf_to_dataclass(arm.actor_rollout_ref[role].fsdp_config)
        # FSDPActorConfig.__post_init__ copies the role strategy (fsdp2) into its engine config.
        assert arm.actor_rollout_ref[role].strategy == "fsdp2"
        object.__setattr__(engine_config, "strategy", arm.actor_rollout_ref[role].strategy)
        assert engine_config.param_offload is False and engine_config.offload_policy is False
        assert engine_config.forward_only is (role == "ref")
        engine = object.__new__(FSDPEngine)
        engine.engine_config = engine_config
        engine.model_config = SimpleNamespace(lora_rank=0, enable_activation_offload=False, freeze_modules=None)
        engine.device_mesh = None
        engine._is_offload_param = engine._is_offload_optimizer = False
        engine._uses_fsdp2_cpu_offload_policy = False
        with (
            patch.object(transformer_impl, "get_fsdp_wrap_policy", return_value=None),
            patch.object(transformer_impl, "get_sharding_strategy", return_value=None),
            patch.object(transformer_impl, "apply_fsdp2") as apply,
            patch.object(transformer_impl, "fsdp2_load_full_state_dict"),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(transformer_impl, "fsdp_version", return_value=2),
        ):
            engine._build_fsdp_module(torch.nn.Linear(2, 2))
        policies[role] = (apply.call_args.args[1]["offload_policy"], engine._uses_fsdp2_cpu_offload_policy)
    assert isinstance(policies["ref"][0], transformer_impl.CPUOffloadPolicy) and policies["ref"][1] is True
    assert policies["actor"] == (None, False)


# Decoder dimensions of the s3/15 base (mixed@1200 export has the same config.json).
S3_15_CONFIG = {
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "vocab_size": 248320,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "tie_word_embeddings": False,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "embd_layer": {
        "compression_rate": 8,
        "downsample_rate": 1,
        "embedding_cls": "audio",
        "freeze_audio_processor": True,
        "projection_cls": "mlp",
        "use_qformer": False,
    },
    "audio_processor": {
        "name": "flash",
        "config": {
            "causal": False,
            "frontend_layers": [{"kernel_size": [3, 3], "out_dim": 1024, "padding": [1, 1], "stride": [1, 1]}],
            "frontend_window_size": 8,
            "hidden_size": 1280,
            "input_size": 80,
            "intermediate_size": 5120,
            "local_conv_dropout": 0.0,
            "local_conv_kernel_size": 31,
            "local_conv_use_glu": True,
            "mask_frontend_padding": True,
            "num_attention_heads": 20,
            "num_hidden_layers": 23,
            "num_key_value_heads": 10,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0,
            "sliding_window": 500,
            "use_fused_kernels": True,
            "use_local_conv": True,
        },
    },
}


def test_full_dec_trainable_parameters_are_decoder_layers_and_final_norm(compose_recipe):
    torch = pytest.importorskip("torch")
    try:
        from hf_qwen35_audio.configuration_qwen3_5_audio import Qwen3_5AudioConfig
        from hf_qwen35_audio.modeling_qwen3_5_audio import Qwen3_5AudioForCausalLM
    except ImportError as error:  # needs the transformers 5 Qwen3.5 stack
        pytest.skip(f"Qwen3.5 audio model unavailable: {error}")
    from verl.workers.engine.fsdp.transformer_impl import freeze_parameters

    arm = compose_recipe(kind="v2_release", name=MIXED_FT_OPT + "_full_dec")
    patterns = list(arm.actor_rollout_ref.model.freeze_modules)
    with torch.device("meta"):
        model = Qwen3_5AudioForCausalLM(Qwen3_5AudioConfig(**S3_15_CONFIG))
    counts = freeze_parameters(model, patterns)
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert set(trainable) - {n for n in trainable if n.startswith("model.layers.")} == {"model.norm.weight"}
    assert trainable["model.norm.weight"] == 4096
    assert counts["trainable"] == sum(trainable.values()) == 6_919_565_824
    assert all(name.startswith(("model.embed_tokens", "lm_head")) for name in frozen)
    assert any(name.startswith("model.embed_tokens_extend.encoder.") for name in frozen)
    assert any(name.startswith("model.embed_tokens_extend.audio_projection") for name in frozen)
    assert {"model.embed_tokens.weight", "lm_head.weight"} <= frozen


MIXED = "remax_v2s3a_v4_ab_eur_fisher_mixed"
CJKCHAR_KEYS = {
    "data.train_data",
    "data.mix",
    *(f"_ml1k_{split}_{group}_train" for split in ("org", "sc23") for group in ("cjk", "noncjk")),
    *(f"reward_map.ml1k_{split}_{group}" for split in ("org", "sc23") for group in ("cjk", "noncjk")),
}
RUN_NAME_KEYS = {
    "trainer.experiment_name",
    "trainer.default_local_dir",
    "trainer.default_hdfs_dir",
    "trainer.validation_data_dir",
    "asr.validation_remote_dir",
    "actor_rollout_ref.rollout.trace.experiment_name",
}


@pytest.mark.parametrize("suffix", ["_ft_opt", "_ft_opt_full_dec"])
def test_mixed_cjkchar_ft_opt_differs_from_mixed_ft_opt_only_by_cjkchar_data(compose_recipe, suffix):
    """The cjkchar fine-tunes are the mixed fine-tunes plus exactly mixed -> mixed_cjkchar's data/reward delta."""
    mixed_arm = compose_recipe(kind="v2_release", name=MIXED + suffix)
    cjk_arm = compose_recipe(kind="v2_release", name=MIXED + "_cjkchar" + suffix)
    cjkchar = _flatten(OmegaConf.to_container(compose_recipe(kind="v2_release", name=MIXED + "_cjkchar"), resolve=True))
    before = _flatten(OmegaConf.to_container(mixed_arm, resolve=True))
    after = _flatten(OmegaConf.to_container(cjk_arm, resolve=True))
    assert cjk_arm.trainer.experiment_name == MIXED + "_cjkchar" + suffix
    # Only these keys follow the run name, and only by exact name substitution.
    for key in RUN_NAME_KEYS:
        assert after[key] == before[key].replace(mixed_arm.trainer.experiment_name, cjk_arm.trainer.experiment_name), (
            key
        )
    differing = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    assert differing == CJKCHAR_KEYS | RUN_NAME_KEYS, sorted(differing ^ (CJKCHAR_KEYS | RUN_NAME_KEYS))
    for key in CJKCHAR_KEYS:
        assert after[key] == cjkchar[key], key
    assert after["reward_map.ml1k_org_cjk"] == after["reward_map.ml1k_sc23_cjk"] == "train_aishell1_char"
