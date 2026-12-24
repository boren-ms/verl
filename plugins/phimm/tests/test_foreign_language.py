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
import pytest
from datasets import Dataset

from recipe.phimm.data.dataset import add_task_info, augment, mask_foreign_language, verl_format_ds
from recipe.phimm.data.prompts import get_task_output, get_task_prompt, resolve_language

TASK = {"style": "verb", "lang_hint": True, "language": "English"}


@pytest.mark.parametrize("language", ["English", "French", "Chinese"])
def test_language_hint_prompt_and_output(language):
    prompt = get_task_prompt("verb", language=language)
    assert "Only include speech" not in prompt
    assert "Omit speech" not in prompt
    assert f"The language is {language}." in prompt
    assert get_task_output("verb", language=language, text="sample") == (
        f"<src={language}><tgt={language}>\n<VERBATIM>\nsample"
    )


def test_language_alias_is_normalized():
    assert resolve_language("en") == "English"
    assert "The language is English." in get_task_prompt(language="en")


def test_configured_script_hint_preserves_reference_and_row_locale():
    ds = Dataset.from_list([{"text": "臺灣軟體", "language": "zh", "locale": "zh-HK"}])
    task = dict(style="display", language="Chinese", lang_hint=True)
    original = add_task_info(ds, **task)[0]
    row = augment(ds, add_task_info={**task, "locale": "zh-TW"})[0]
    assert original["prompt"] == "Transcribe the audio clip into text.<audio>\nThe language is Chinese."
    assert row["prompt"] == original["prompt"] + " Use Traditional Chinese for the transcription."
    assert row["gt_output"] == original["gt_output"] == "<src=Chinese><tgt=Chinese>\n<READABLE>\n臺灣軟體"
    assert row["text"] == original["text"] == "臺灣軟體"
    assert row["locale"] == original["locale"] == "zh-HK"
    assert row["language"] == original["language"] == "Chinese"


@pytest.mark.parametrize("num_proc", [None, 2])
def test_task_locale_survives_null_first_arrow_writer_batches(num_proc):
    # Each worker first writes a complete batch without a locale, then a script hint.
    rows = ([{"text": "hello", "language": "en"}] * 1000 + [{"text": "здраво", "language": "sr-Cyrl-RS"}]) * 2
    result = add_task_info(Dataset.from_list(rows), lang_hint=True, num_proc=num_proc)
    assert len(result) == len(rows)
    assert result[0]["task_locale"] is None
    assert result[1000]["task_locale"] == result[2001]["task_locale"] == "sr-Cyrl-RS"
    assert result[1000]["language"] == "Serbian"
    assert result[1000]["text"] == "здраво"
    assert "Cyrillic" in result[1000]["prompt"]


@pytest.mark.parametrize("num_proc", [None, 2])
@pytest.mark.parametrize("message_prompt", [False, True])
def test_rl_formatting_preserves_nullable_nested_metadata(num_proc, message_prompt):
    # Formatting creates a new struct: it must retain the input column schemas,
    # including custom nested fields, across writer batches and worker shards.
    common = {"id": "first", "text": "hello", "language": "en", "audio_path": ["a.wav"]}
    rows = (
        [{**common, "locale": None, "metadata": {"speaker": None}, "keywords": None}] * 1000
        + [
            {
                **common,
                "id": "last",
                "language": "sr-Cyrl-RS",
                "locale": "sr-RS",
                "metadata": {"speaker": "s1"},
                "keywords": ["здраво"],
            }
        ]
    ) * 2
    prepared = add_task_info(Dataset.from_list(rows), lang_hint=True)
    if message_prompt:
        prepared = prepared.map(lambda row: {"prompt": [{"role": "user", "content": row["prompt"]}]})
    result = verl_format_ds(prepared, extra_keys=["metadata", "missing"], num_proc=num_proc)
    assert len(result) == len(prepared)
    assert result[0]["extra_info"]["task_locale"] is None
    assert result[0]["extra_info"]["keywords"] == [""]
    for index in (1000, 2001):
        row = result[index]
        assert row["extra_info"] == {
            "id": "last",
            "language": "Serbian",
            "locale": "sr-RS",
            "task_locale": "sr-Cyrl-RS",
            "keywords": ["здраво"],
            "metadata": {"speaker": "s1"},
            "missing": None,
        }
        assert row["audio_path"] == ["a.wav"]
        assert row["reward_model"] == {
            "ground_truth": prepared[index]["text"],
            "gt_output": prepared[index]["gt_output"],
        }
        prompt = prepared[index]["prompt"]
        assert row["prompt"] == (prompt if message_prompt else [{"role": "user", "content": prompt}])


def test_config_language_overrides_audio_language():
    ds = Dataset.from_list([{"text": "Hello", "language": "en_fr"}])
    row = add_task_info(ds, **TASK)[0]
    assert row["language"] == "English"
    assert "The language is English." in row["prompt"]
    assert row["gt_output"] == "<src=English><tgt=English>\n<VERBATIM>\nHello"


def test_language_hint_does_not_rewrite_reference():
    ds = Dataset.from_list(
        [
            {
                "text": "Hello bonjour",
                "language": "en_fr",
                "components": [{"text": "Hello", "language": "en"}, {"text": "bonjour", "language": "fr"}],
            }
        ]
    )
    row = add_task_info(ds, **TASK)[0]
    assert row["text"] == "Hello bonjour"
    assert row["gt_output"] == (
        "<src=English><tgt=English>\n<VERBATIM>\nHello\n<src=French><tgt=French>\n<VERBATIM>\nbonjour"
    )


def test_language_hint_can_be_disabled():
    ds = Dataset.from_list([{"text": "Hello", "language": "en_fr"}])
    row = add_task_info(ds, **{**TASK, "lang_hint": False})[0]
    assert "Only include speech" not in row["prompt"]
    assert "The language is" not in row["prompt"]
    assert row["language"] == "English"
    assert row["gt_output"] == "<src=English><tgt=English>\n<VERBATIM>\nHello"


def test_exclusion_uses_configured_target_for_merged_audio_without_rewriting_references():
    ds = Dataset.from_list(
        [{"audio_path": ["en.wav", "fr.wav"], "random_merge_count": 2, "language": "en_fr", "text": "Hello bonjour"}]
    )
    row = augment(ds, add_task_info={**TASK, "target_only": True})[0]
    assert row["language"] == "English"
    assert "Transcribe only speech in English." in row["prompt"]
    assert "The languages are English and French." not in row["prompt"]
    assert row["text"] == "Hello bonjour"
    assert row["gt_output"].endswith("Hello bonjour")


def test_exclusion_does_not_infer_target_from_source_language():
    ds = Dataset.from_list([{"text": "Bonjour", "language": "fr"}])
    with pytest.raises(ValueError, match="explicit known target languages"):
        add_task_info(ds, lang_hint=True, target_only=True)


@pytest.mark.parametrize("language", ["en_fr", "English French"])
def test_multiple_targets_override_merged_source_languages(language):
    ds = Dataset.from_list(
        [{"audio_path": ["en.wav", "zh.wav"], "random_merge_count": 2, "language": "en_zh", "text": "Hello"}]
    )
    row = augment(ds, add_task_info={**TASK, "language": language, "target_only": True})[0]
    assert row["language"] == "English French"
    assert row["prompt"].endswith(
        "The languages are English and French.\n"
        "Transcribe only speech in English and French."
        " Omit speech in all other languages without translating it."
    )
    assert row["text"] == "Hello"


@pytest.mark.parametrize(
    "language,text,expected",
    [
        ("en", "Hello there", "Hello there"),
        ("fr", "Bonjour", "<foreign_language>"),
    ],
)
def test_mask_before_prompt_and_ground_truth(language, text, expected):
    ds = Dataset.from_list([{"text": text, "language": language}])
    row = augment(ds, mask_foreign_language={}, add_task_info=TASK, version="2609")[0]
    assert row["text"] == expected
    assert row["language"] == "English"
    assert "The language is English." in row["prompt"]
    assert row["gt_output"].endswith(expected)


@pytest.mark.parametrize("info", [{**TASK, "lang_hint": False}, {**TASK, "style": "lex"}])
def test_noop_without_hint_and_verbatim(info):
    ds = Dataset.from_list([{"text": "Bonjour", "language": "fr"}])
    assert mask_foreign_language(ds, task_info=info)[0] == ds[0]


@pytest.mark.parametrize("source_language", ["en_fr", "en"])
def test_mixed_segments_mask_foreign_text(source_language):
    components = [
        {"text": "Hello", "language": "en"},
        {"text": "bonjour", "language": "fr"},
        {"text": "world", "language": "en"},
    ]
    ds = Dataset.from_list([{"text": "Hello bonjour world", "language": source_language, "components": components}])
    row = augment(ds, mask_foreign_language={}, add_task_info=TASK, version="2609")[0]
    assert row["text"] == "Hello <foreign_language> world"
    assert row["components"] is None
    assert "The language is English." in row["prompt"]
    assert row["gt_output"].endswith("Hello <foreign_language> world")


def test_mixed_segments_keep_text_spacing_and_punctuation():
    components = [
        {"text": "Hello,", "language": "en"},
        {"text": "안녕", "language": "ko"},
        {"text": "world!", "language": "en"},
    ]
    ds = Dataset.from_list([{"text": "Hello, 안녕world!", "language": "en_ko", "components": components}])
    assert mask_foreign_language(ds, task_info=TASK)[0]["text"] == "Hello, <foreign_language>world!"


def test_mixed_segments_require_complete_language_boundaries():
    missing = Dataset.from_list([{"text": "Hello bonjour", "language": "en_fr"}])
    with pytest.raises(ValueError, match="requires language-labelled components"):
        mask_foreign_language(missing, task_info=TASK)
    partial = Dataset.from_list(
        [
            {
                "text": "Hello bonjour world",
                "language": "en_fr",
                "components": [{"text": "Hello", "language": "en"}, {"text": "bonjour", "language": "fr"}],
            }
        ]
    )
    with pytest.raises(ValueError, match="must cover the original transcription"):
        mask_foreign_language(partial, task_info=TASK)


def test_monolingual_components_are_masked_as_one_utterance():
    components = [{"text": "Bon", "language": "fr"}, {"text": "jour", "language": "fr"}]
    ds = Dataset.from_list([{"text": "Bon jour", "language": "fr", "components": components}])
    row = augment(ds, mask_foreign_language={}, add_task_info=TASK, version="2609")[0]
    assert row["text"] == "<foreign_language>"
    assert row["components"] is None
    assert row["gt_output"].endswith("<foreign_language>")


def test_mixed_and_monolingual_rows_can_share_a_dataset():
    rows = [
        {
            "text": "Hello bonjour",
            "language": "en_fr",
            "components": [{"text": "Hello", "language": "en"}, {"text": "bonjour", "language": "fr"}],
        },
        {"text": "Bonjour", "language": "fr", "components": None},
    ]
    result = mask_foreign_language(Dataset.from_list(rows), task_info=TASK)
    assert result[0]["text"] == "Hello <foreign_language>"
    assert result[1]["text"] == "<foreign_language>"


@pytest.mark.parametrize("language", ["Unknown", "not-a-language"])
def test_unknown_language_is_not_guessed(language):
    ds = Dataset.from_list([{"text": "Hello", "language": language}])
    with pytest.raises(ValueError, match="known component language"):
        mask_foreign_language(ds, task_info=TASK)


def test_invalid_hint_cannot_mask_valid_speech():
    ds = Dataset.from_list([{"text": "Hello", "language": "en"}])
    with pytest.raises(ValueError, match="known hint language"):
        mask_foreign_language(ds, task_info={**TASK, "language": "not-a-language"})


@pytest.mark.parametrize(
    "identifier,source,target",
    [
        ("zh-TW", "Chinese", "Taiwanese"),
        ("zh-HK", "Cantonese", "Cantonese"),
    ],
)
def test_task_info_locale_id_and_explicit_output_locale(identifier, source, target):
    ds = Dataset.from_list([{"text": "臺灣", "locale": "en-US"}])
    row = add_task_info(ds, style="display", language=identifier, lang_hint=True, output_locale=identifier)[0]
    assert row["language"] == source
    assert row["prompt"].endswith(f"The language is {source}. Use Traditional Chinese for the transcription.")
    assert row["gt_output"] == f"<src={source}><tgt={target}>\n<READABLE>\n臺灣"
    assert row["locale"] == "en-US" and row["text"] == "臺灣"
