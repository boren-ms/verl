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
"""ASR OPD format-header helpers: header split, BPE header/body tokens and the teacher prefix."""

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.distill import (
    NATIVE_TEACHER_PREFIX,
    format_header_split,
    mask_format_tokens,
    teacher_prefix_ids,
)


class _CharTokenizer:
    """One token per character; decoding joins them back."""

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize(
    "text,header",
    [
        ("<VERBATIM>hello", "<VERBATIM>"),
        ("<VERBATIM>\nhello", "<VERBATIM>\n"),
        ("<src=English><tgt=English>\n<VERBATIM>\nhello", "<src=English><tgt=English>\n<VERBATIM>\n"),
        ("hello <VERBATIM>", ""),
        ("<VERBATIM", ""),
        ("<VERBATIM>", "<VERBATIM>"),
    ],
)
def test_format_header_split_counts_only_header_tokens(text, header):
    tok = _CharTokenizer()
    assert format_header_split(tok, tok.encode(text))[0] == len(header)


class _PieceTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


@pytest.mark.parametrize(
    "pieces,ids,expected",
    [
        # Qwen BPE merges the closing '>' with the first body characters: '<','VER','BAT','IM','>In'.
        ({1: "<", 2: "VER", 3: "BAT", 4: "IM", 5: ">In", 6: " the"}, [1, 2, 3, 4, 5, 6], (5, "In")),
        ({1: "<", 2: "VER", 3: "BAT", 4: "IM", 5: ">", 6: "Okay"}, [1, 2, 3, 4, 5, 6], (5, "")),
        # The header ends at a token boundary and the next token starts with a newline + body.
        ({1: "<VERBATIM>", 2: "\nIn", 3: " x"}, [1, 2, 3], (2, "In")),
        ({1: "<VERBATIM>\n", 2: "In"}, [1, 2], (1, "")),
        ({1: "In", 2: " the"}, [1, 2], (0, "")),
        ({1: "<VERBATIM"}, [1], (0, "")),
    ],
)
def test_format_header_split_masks_tokens_straddling_header_and_body(pieces, ids, expected):
    assert format_header_split(_PieceTokenizer(pieces), ids) == expected


@pytest.mark.parametrize(
    "config,expected",
    [
        ({}, False),
        ({"opd": None}, False),
        ({"opd": {"mask_format_tokens": False}}, False),
        ({"opd": {"mask_format_tokens": True}}, True),
    ],
)
def test_mask_format_tokens_defaults_to_pre_opd_behavior(config, expected):
    assert mask_format_tokens(OmegaConf.create(config)) is expected


@pytest.mark.parametrize("leftover", ["", "In"])
def test_teacher_prefix_is_native_header_and_reencoded_leftover(leftover):
    tok = _CharTokenizer()
    assert teacher_prefix_ids(tok, leftover) == tok.encode(NATIVE_TEACHER_PREFIX) + tok.encode(leftover)


@pytest.mark.parametrize(
    "language,locale,label",
    [
        ("en", None, "English"),
        ("zh-CN", None, "Chinese"),
        ("fr", None, "French"),
        ("English Chinese", None, "English Chinese"),
        (None, "sr-Cyrl-RS", "Serbian"),
        ("Serbian", "sr-Cyrl-RS", "Serbian"),
        (None, "zh-HK", "Cantonese"),
        (None, None, "English"),
    ],
)
def test_teacher_prefix_resolves_sample_language_and_locale(language, locale, label):
    tok = _CharTokenizer()
    assert tok.decode(teacher_prefix_ids(tok, "body", language=language, locale=locale)) == (
        f"<src={label}><tgt={label}>\n<VERBATIM>\nbody"
    )


def test_serbian_script_survives_dataset_formatting():
    import datasets

    from recipe.phimm.data.dataset import add_task_info, verl_format_ds

    ds = datasets.Dataset.from_list([{"id": "sr", "audio_path": "unused.wav", "text": "пример"}])
    row = verl_format_ds(add_task_info(ds, language="sr-Cyrl-RS", style="verb", lang_hint=True))[0]
    assert row["extra_info"]["task_locale"] == "sr-Cyrl-RS"
    assert "Serbian Cyrillic script" in row["prompt"][0]["content"]
    tok = _CharTokenizer()
    info = row["extra_info"]
    assert tok.decode(teacher_prefix_ids(tok, "", language=info["language"], locale=info["task_locale"])) == (
        "<src=Serbian><tgt=Serbian>\n<VERBATIM>\n"
    )


def _fused_config(**overrides):
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "opd": {"fused_old_log_prob": True},
            "distillation": {"teacher_models": {"teacher_model": {"model_path": "teacher"}}},
            "data": {"train_batch_size": 112},
            "actor_rollout_ref": {
                "actor": {"ppo_epochs": 1, "ppo_mini_batch_size": 112, "calculate_entropy": True, "entropy_coeff": 0},
                "rollout": {"calculate_log_probs": True},
            },
            "algorithm": {"rollout_correction": {"rollout_is": "token", "rollout_is_threshold": 5, "rollout_rs": None}},
            "trainer": {"v1": {"trainer_mode": "sync", "sync": {}}},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(config, key, value)
    return config


def test_fused_old_log_prob_requires_one_update_per_step():
    import pytest

    from recipe.phimm.agentic.distill import opd_fused_old_log_prob

    assert opd_fused_old_log_prob(_fused_config())
    assert not opd_fused_old_log_prob(_fused_config(**{"opd.fused_old_log_prob": False}))
    for key, value in {
        "actor_rollout_ref.model.override_config.attention_dropout": 0.1,
        "actor_rollout_ref.model.override_config.nested.embd_pdrop": 0.1,
        "actor_rollout_ref.actor.ppo_epochs": 2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 56,
        "distillation.teacher_models.teacher_model.model_path": None,
        "actor_rollout_ref.rollout.calculate_log_probs": False,
        "algorithm.rollout_correction.rollout_rs": "token_k1",
        "algorithm.rollout_correction.bypass_mode": True,
        "trainer.v1.sync.parameter_sync_step": 2,
        "actor_rollout_ref.actor.calculate_entropy": False,
        "actor_rollout_ref.actor.entropy_coeff": 0.01,
    }.items():
        with pytest.raises(ValueError, match="opd.fused_old_log_prob requires"):
            opd_fused_old_log_prob(_fused_config(**{key: value}))
