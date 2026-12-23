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
"""Style, language, and language-selection behavior for ASR prompts and outputs."""

import pytest

from recipe.phimm.data.prompts import get_task_output, get_task_prompt
from recipe.phimm.reward.asr_response import get_hyp_text


@pytest.mark.parametrize(
    "style,tag,instruction",
    [
        ("verb", "VERBATIM", "Transcribe verbatim, including all filler words and disfluencies."),
        ("lex", "LEXICAL", "Output must be in lexical format."),
        ("display", "READABLE", ""),
    ],
)
def test_style_and_language(style, tag, instruction):
    prompt = get_task_prompt(style, "en")
    assert prompt.count("<audio>") == 1
    expected = "Transcribe the audio clip into text."
    if instruction:
        expected += f" {instruction}"
    assert prompt == f"{expected}<audio>\nThe language is English."
    assert "Only include" not in prompt
    assert "Omit speech" not in prompt
    assert prompt.endswith("The language is English.")
    output = get_task_output(style, "en", "Hello")
    assert output == f"<src=English><tgt=English>\n<{tag}>\nHello"
    assert get_hyp_text(output) == "Hello"


@pytest.mark.parametrize("style", ["asr", "rare_asr", "biasing", "invalid"])
@pytest.mark.parametrize("api", [get_task_prompt, get_task_output])
def test_unknown_style_is_rejected(api, style):
    with pytest.raises(ValueError, match="Unknown style"):
        api(style=style)


@pytest.mark.parametrize("style", ["verb", "lex", "display"])
def test_prompt_without_language_requests_detection(style):
    prompt = get_task_prompt(style=style)
    assert prompt.startswith("Detect the language and transcribe")
    assert prompt.endswith("<audio>")
    assert prompt.count("<audio>") == 1


def test_language_hint_can_describe_multiple_languages():
    prompt = get_task_prompt(language="en_fr")
    assert prompt.endswith("<audio>\nThe languages are English and French.")
    assert prompt.count("<audio>") == 1


@pytest.mark.parametrize("style", ["verb", "lex", "display"])
@pytest.mark.parametrize("locale", ["zh-TW", "zh-tw", "ZH-TW", "zh-HK"])
def test_traditional_chinese_script_hint(style, locale):
    base = get_task_prompt(style, "Chinese")
    assert get_task_prompt(style, "Chinese", locale=locale) == (
        base + " Use Traditional Chinese for the transcription."
    )


@pytest.mark.parametrize(
    "locale,language,script",
    [
        ("bs-BA", "Bosnian", "Bosnian Latin script"),
        ("hr", "Croatian", "Croatian Latin script"),
        ("kk-KZ", "Kazakh", "Kazakh Cyrillic script"),
        ("ky-KG", "Kyrgyz", "Kyrgyz Cyrillic script"),
        ("mt-MT", "Maltese", "Maltese Latin script"),
        ("sr-Cyrl-RS", "Serbian", "Serbian Cyrillic script"),
        ("yue-CN", "Cantonese", "Simplified Chinese"),
    ],
)
def test_other_moe_script_hints(locale, language, script):
    assert get_task_prompt(language=language, locale=locale).endswith(f" Use {script} for the transcription.")


@pytest.mark.parametrize("locale", [None, "", "en-US", "zh-CN", "unknown"])
def test_unmapped_locale_preserves_prompt(locale):
    assert get_task_prompt(language="Chinese", locale=locale) == get_task_prompt(language="Chinese")


def test_script_hint_with_detection_and_target_only():
    prompt = get_task_prompt("display", "Chinese", lang_hint=False, locale="zh-TW")
    assert prompt == (
        "Detect the language and transcribe the audio clip into text.<audio>"
        " Use Traditional Chinese for the transcription."
    )
    targeted = get_task_prompt("display", "Chinese", target_only=True, locale="zh-TW")
    assert "The language is Chinese. Use Traditional Chinese for the transcription.\nTranscribe only" in targeted


@pytest.mark.parametrize("style", ["verb", "lex", "display"])
@pytest.mark.parametrize(
    "language,targets",
    [
        ("en", "English"),
        ("en_fr", "English and French"),
        ("English French", "English and French"),
        ("en_fr_zh", "English and French and Chinese"),
    ],
)
def test_target_only_guides_transcription(style, language, targets):
    prompt = get_task_prompt(style=style, language=language, target_only=True)
    hint = f"The language is {targets}." if language == "en" else f"The languages are {targets}."
    assert prompt.endswith(
        f"<audio>\n{hint}\nTranscribe only speech in {targets}."
        " Omit speech in all other languages without translating it."
    )
    assert "Detect the language" not in prompt
    assert prompt.count("<audio>") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"language": "unknown"},
        {"language": "not-a-language"},
        {"language": "en_unknown"},
        {"language": "random"},
        {"language": "English", "lang_hint": False},
    ],
)
def test_excluding_languages_requires_explicit_known_targets(kwargs):
    with pytest.raises(ValueError, match="requires lang_hint=True and explicit known target languages"):
        get_task_prompt(target_only=True, **kwargs)


@pytest.mark.parametrize("style", ["verb", "lex", "display"])
def test_language_hint_can_be_disabled(style):
    prompt = get_task_prompt(style=style, language="English", lang_hint=False)
    assert prompt.startswith("Detect the language and transcribe")
    assert prompt.endswith("<audio>")
    assert "The language is" not in prompt
    assert "Only include" not in prompt


def test_components_preserve_prepared_references():
    components = [{"language": "en", "text": "Hello"}, {"language": "fr", "text": "Bonjour"}]
    output = get_task_output(language="English", components=components)
    assert "<src=English><tgt=English>\n<VERBATIM>\nHello" in output
    assert "<src=French><tgt=French>\n<VERBATIM>\nBonjour" in output


def test_wholly_foreign_components_are_not_silently_discarded():
    assert get_task_output(language="English", components=[{"language": "fr", "text": "Bonjour"}]) == (
        "<src=French><tgt=French>\n<VERBATIM>\nBonjour"
    )


def test_components_keep_explicit_translation_targets():
    assert get_task_output("lex", components=[{"language": "fr", "target_language": "en", "text": "Hello"}]) == (
        "<src=French><tgt=English>\n<LEXICAL>\nHello"
    )


@pytest.mark.parametrize(
    "identifier,language,script",
    [
        ("ZH-TW", "Chinese", "Traditional Chinese"),
        ("zh-HK", "Cantonese", "Traditional Chinese"),
        ("yue-CN", "Cantonese", "Simplified Chinese"),
        ("sr-Cyrl-RS", "Serbian", "Serbian Cyrillic script"),
        ("en-US", "English", None),
        ("bs-BA", "Bosnian", "Bosnian Latin script"),
        ("nb-NO", "Norwegian", None),
        ("tpi-PG", "Tok Pisin", None),
    ],
)
def test_locale_language_identifier(identifier, language, script):
    prompt = get_task_prompt("display", identifier)
    expected = f"Transcribe the audio clip into text.<audio>\nThe language is {language}."
    if script:
        expected += f" Use {script} for the transcription."
    assert prompt == expected


@pytest.mark.parametrize("language", ["Tok Pisin", "Haitian Creole", "Central Kurdish", "Northern Sotho"])
def test_multiword_language_is_not_codeswitch(language):
    assert get_task_prompt(language=language, target_only=True).count(f"The language is {language}.") == 1
    assert f"Transcribe only speech in {language}." in get_task_prompt(language=language, target_only=True)


@pytest.mark.parametrize(
    "locale,source,target",
    [
        ("zh-TW", "Chinese", "Taiwanese"),
        ("ZH-CN", "Chinese", "Mandarin"),
        ("zh-CN-sichuan", "Chinese", "Mandarin"),
        ("wuu-CN", "Chinese", "Mandarin"),
        ("zh-HK", "Cantonese", "Cantonese"),
        ("yue-CN", "Cantonese", "Cantonese"),
        ("en-US", "English", "English"),
    ],
)
def test_explicit_moe_output_locale(locale, source, target):
    assert get_task_output("display", source, "unchanged", locale=locale) == (
        f"<src={source}><tgt={target}>\n<READABLE>\nunchanged"
    )


def test_output_locale_preserves_foreign_components_and_translation_targets():
    output = get_task_output(
        "display",
        "Chinese",
        components=[
            {"language": "Chinese", "text": "臺灣"},
            {"language": "French", "text": "Bonjour"},
            {"language": "Chinese", "target_language": "English", "text": "Taiwan"},
            {"language": "Chinese", "locale": "zh-CN", "text": "中国"},
        ],
        locale="zh-TW",
    )
    assert output == (
        "<src=Chinese><tgt=Taiwanese>\n<READABLE>\n臺灣\n"
        "<src=French><tgt=French>\n<READABLE>\nBonjour\n"
        "<src=Chinese><tgt=English>\n<READABLE>\nTaiwan\n"
        "<src=Chinese><tgt=Mandarin>\n<READABLE>\n中国"
    )
