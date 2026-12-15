# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""验证 Agent DTEST 正式配置、等权汇总与 MoE 复算输入审计。"""

import copy
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from plugins.phimm.scripts.agent_dtest.score import audit_dataset, moe_clean
from recipe.phimm.agentic.scoring import aggregate_error_rates, baseline_error_rates

ROOT = Path(__file__).resolve().parents[2]
LOCALES = ("en_us", "fr_fr", "de_de", "es_es", "es_mx", "it_it", "ja_jp", "pt_br")


def load_config(name):
    """使用正式 Hydra 入口加载配置，同时允许无 GPU 依赖的环境运行。"""
    directory = ROOT / "plugins/phimm/src/recipe/phimm/config"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    search_path = f"hydra.searchpath=[file://{directory},file://{ROOT / 'verl/trainer/config'}]"
    with initialize_config_dir(config_dir=str(directory / "v2611_dev/eval"), version_base=None):
        return compose(config_name=name, overrides=[search_path])


@pytest.mark.parametrize("variant", ["hint", "moe"])
def test_official_configs_preserve_tmp_protocol(variant):
    config = load_config(f"eval_agent_dtest_{variant}")
    datasets = config.data.val_data[0]
    assert len(datasets) == 8
    assert config.data.max_audio_dur == 30
    assert config.data.max_prompt_length == 2048
    assert config.trainer.val_only is True
    assert config.trainer.nnodes == 1
    assert config.trainer.n_gpus_per_node == 8
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert config.actor_rollout_ref.rollout.seed == 0
    assert config.actor_rollout_ref.rollout.custom.validation_response_length == 512
    assert config.actor_rollout_ref.rollout.val_kwargs.do_sample is False
    for locale, dataset in zip(LOCALES, datasets, strict=True):
        assert dataset.jsonl_paths.startswith("az://orngwus2cresco/data/boren/data/Evaluation/agent_dtest_20261213_v1/")
        assert dataset.add_task_info.style == "display"
        assert dataset.add_task_info.lang_hint is True
        assert dataset.add_task_info.locale.lower().replace("-", "_") == locale
        fields = dataset.post_process.add_field.fields
        assert fields.data_source == f"agent_{locale}"
        if variant == "moe":
            assert fields.prompt == "Transcribe the audio clip into text.<audio>"
        else:
            assert "prompt" not in fields
        assert dataset.post_process.verl_format.extra_keys == ["entity_transcription"]
        scorer = config.rewards[config.reward_map[fields.data_source]]
        assert scorer.path == "recipe/phimm/reward/asr_inhouse_measure.py"
        assert scorer.name == "eval_score"
        assert scorer.reward_kwargs.locale == locale.replace("_", "-")
        assert scorer.reward_kwargs.compute_eer is False
    assert "tmp/agent_dtest_eval" not in OmegaConf.to_yaml(config)


def test_suite_averages_corpus_rates_equally_and_omits_incomplete_suite():
    config = load_config("eval_agent_dtest_hint")
    sources = [f"agent_{locale}" for locale in LOCALES]
    sources.insert(0, sources[0])
    counts = {"dter_n_err": [1, 1, 3, 5, 7, 9, 11, 13, 15], "dter_n_ref": [10, 90] + [10] * 7}
    metrics = aggregate_error_rates(sources, counts)
    result = baseline_error_rates(metrics, config.asr.validation_baseline)
    assert metrics["val-core/agent_en_us/dter_p_err/mean@1"] == 0.02
    expected = (0.02 + sum([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])) / 8
    assert result["val-core/agent/dter_p_err/mean@1"] == pytest.approx(expected)
    assert result["val-baseline/agent/dter_p_err/mean@1"] == pytest.approx(0.121225)
    del metrics["val-core/agent_pt_br/dter_p_err/mean@1"]
    assert "val-core/agent/dter_p_err/mean@1" not in baseline_error_rates(metrics, config.asr.validation_baseline)


@pytest.fixture
def audit_input():
    """返回一个带原始 Display 参考的最小生成样例。"""
    reference = "Hi <disfluency>um</disfluency>."
    row = {
        "asr_detail": {
            "extra_info": {"id": "uuid-1"},
            "segment_outputs": ["<ASR><TXT>Hi.</TXT></ASR>"],
            "prompt": [{"role": "user", "content": "Transcribe the audio clip into text.<audio>"}],
        },
        "gts": reference,
        "dter_n_err": 1,
        "dter_n_ref": 2,
    }
    return row, [{"id": "uuid-1", "text": reference}]


def test_audit_preserves_raw_reference_and_moe_cleaning(audit_input):
    row, manifest = audit_input
    result, tsv = audit_dataset([row], manifest, language="English", variant="moe")
    assert result["native_ter"] == 50
    assert result["missing"] == 0
    assert tsv == "uuid-1\tHi.\tHi <disfluency>um</disfluency>.\n"
    row["asr_detail"]["prompt"][0]["content"] += "\nThe language is English."
    audit_dataset([row], manifest, language="English", variant="hint")


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra", "reference", "prompt", "duplicate_manifest"])
def test_audit_rejects_invalid_results(audit_input, problem):
    row, manifest = copy.deepcopy(audit_input)
    rows = [row]
    if problem == "duplicate":
        rows.append(row)
    elif problem == "missing":
        rows = []
    elif problem == "extra":
        row["asr_detail"]["extra_info"]["id"] = "unexpected"
    elif problem == "reference":
        row["gts"] = "Hi."
    elif problem == "prompt":
        row["asr_detail"]["prompt"][0]["content"] = "Wrong prompt"
    elif problem == "duplicate_manifest":
        manifest.append(manifest[0])
    with pytest.raises(ValueError):
        audit_dataset(rows, manifest, language="English", variant="moe")


@pytest.mark.parametrize(
    "raw,expected",
    [("Hi.", "Hi."), ("<ASR><TXT>Hi.</TXT></ASR>", "Hi."), ("Audio Language: English\n<TXT>Hi.</TXT>", "Hi.")],
)
def test_moe_protocol_cleanup(raw, expected):
    assert moe_clean(raw) == expected
