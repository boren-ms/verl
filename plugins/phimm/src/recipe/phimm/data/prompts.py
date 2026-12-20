# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Task prompts and response formatting for model 2609."""

import random

from recipe.phimm.utils.languages import LANG_NAME_TO_NAME, LANGUAGES, get_language_name, split_languages

STYLES = {
    "verb": ("Transcribe verbatim, including all filler words and disfluencies.", "VERBATIM"),
    "lex": ("Output must be in lexical format.", "LEXICAL"),
    "display": ("", "READABLE"),
}

# Match MoE's LOCALE_SCRIPT_IN_PROMPT, using case-insensitive locale keys.
LOCALE_SCRIPTS = {
    "bs": "Bosnian Latin script",
    "bs-ba": "Bosnian Latin script",
    "hr": "Croatian Latin script",
    "hr-hr": "Croatian Latin script",
    "kk": "Kazakh Cyrillic script",
    "kk-kz": "Kazakh Cyrillic script",
    "ky": "Kyrgyz Cyrillic script",
    "ky-kg": "Kyrgyz Cyrillic script",
    "mt": "Maltese Latin script",
    "mt-mt": "Maltese Latin script",
    "sr": "Serbian Cyrillic script",
    "sr-rs": "Serbian Cyrillic script",
    "sr-cyrl-rs": "Serbian Cyrillic script",
    "zh-hk": "Traditional Chinese",
    "zh-tw": "Traditional Chinese",
    "yue-cn": "Simplified Chinese",
}

# MoE's LOCALE_SCRIPT_IN_TARGET. Source labels retain the spoken language;
# only the target label identifies its locale-specific written form.
LOCALE_OUTPUT_LABELS = {
    **dict.fromkeys(
        (
            "zh",
            "zh-cn",
            "zh-cn-shaanxi",
            "zh-cn-anhui",
            "zh-cn-shandong",
            "zh-cn-henan",
            "hsn-cn",
            "wuu-cn",
            "zh-cn-tianjin",
            "zh-cn-sichuan",
            "nan-cn",
            "cjy-cn",
            "zh-cn-gansu",
            "zh-cn-liaoning",
        ),
        "Mandarin",
    ),
    "zh-hk": "Cantonese",
    "zh-tw": "Taiwanese",
    "yue-cn": "Cantonese",
}


def resolve_language(language):
    """Normalize language names/codes and resolve a random language if requested."""
    if language and language.lower() == "random":
        language = random.choice(tuple(LANGUAGES))
    return get_language_name(language)


def add_language_hint(prompt, languages):
    """Request detection or append a hint using already-resolved language names."""
    if not languages:
        return "Detect the language and " + prompt[0].lower() + prompt[1:]
    if len(languages) == 1:
        prompt += f"\nThe language is {languages[0]}."
    elif languages:
        prompt += f"\nThe languages are {' and '.join(languages)}."
    return prompt


def add_target_language_guidance(prompt, language, *, lang_hint=True):
    """Validate target languages and ask the model to omit other speech."""
    languages = [resolve_language(part) for part in split_languages(language)]
    if (
        not lang_hint
        or not languages
        or language.lower() == "random"
        or any(lang.casefold() not in LANG_NAME_TO_NAME for lang in languages)
    ):
        raise ValueError("target_only requires lang_hint=True and explicit known target languages")
    return (
        f"{prompt}\nTranscribe only speech in {' and '.join(languages)}."
        " Omit speech in all other languages without translating it."
    )


def get_task_prompt(style="verb", language=None, *, lang_hint=True, target_only=False, locale=None):
    """Build an ASR prompt with optional language and explicit locale script hints."""
    if style not in STYLES:
        raise ValueError(f"Unknown style: {style!r}; expected verb, lex, or display")
    prompt = "Transcribe the audio clip into text."
    if instruction := STYLES[style][0]:
        prompt += f" {instruction}"
    languages = [resolve_language(part) for part in split_languages(language)]
    if lang_hint == "none":
        # Stage-1 native layout (MoE asr / asr-verbatim, instruction_first): no language line and
        # no "Detect the language" rewrite; the instruction ends at the audio placeholder.
        prompt = f"{prompt}<audio>"
    else:
        prompt = add_language_hint(f"{prompt}<audio>", languages if lang_hint else [])
    locale = locale or (language if language and "-" in language else None)
    if locale and (script := LOCALE_SCRIPTS.get(locale.casefold())):
        prompt += f" Use {script} for the transcription."
    if target_only:
        prompt = add_target_language_guidance(prompt, language, lang_hint=lang_hint)
    return prompt


def get_task_output(style="verb", language=None, text="", components=None, *, locale=None):
    """Format prepared references; language selection belongs to preprocessing."""
    if style not in STYLES:
        raise ValueError(f"Unknown style: {style!r}; expected verb, lex, or display")
    language = resolve_language(language)
    segments = components or [{"language": language, "text": text}]
    outputs = []
    for segment in segments:
        source = segment.get("language", language)
        target = segment.get("target_language", source)
        source = resolve_language(source)
        target = resolve_language(target)
        output_locale = segment.get("locale") or locale
        if output_locale and "target_language" not in segment and resolve_language(output_locale) == source:
            key = output_locale.casefold()
            target = LOCALE_OUTPUT_LABELS.get(key, LOCALE_OUTPUT_LABELS.get(key.split("-", 1)[0], target))
        outputs.append(f"<src={source}><tgt={target}>\n<{STYLES[style][1]}>\n{segment.get('text', '')}")
    return "\n".join(outputs)
