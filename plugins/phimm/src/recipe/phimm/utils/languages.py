# Copyright 2026 Individual Contributor: Bo Ren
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

import re

LANGUAGES = {
    "english": "en",
    "chinese": "zh",
    "cantonese": "yue",
    "japanese": "ja",
    "korean": "ko",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "portuguese": "pt",
    "italian": "it",
    "dutch": "nl",
    "russian": "ru",
    "polish": "pl",
    "czech": "cs",
    "turkish": "tr",
    "arabic": "ar",
    "hindi": "hi",
    "thai": "th",
    "vietnamese": "vi",
    "indonesian": "id",
    "malay": "ms",
    "tagalog": "tl",
    "swedish": "sv",
    "danish": "da",
    "norwegian": "no",
    "finnish": "fi",
    "hungarian": "hu",
    "romanian": "ro",
    "greek": "el",
    "hebrew": "he",
    "ukrainian": "uk",
    "catalan": "ca",
    "galician": "gl",
    "welsh": "cy",
    "persian": "fa",
    "urdu": "ur",
    "assamese": "as",
    "bengali": "bn",
    "odia": "or",
    "punjabi": "pa",
    "tamil": "ta",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
    "kannada": "kn",
    "malayalam": "ml",
    "swahili": "sw",
    "afrikaans": "af",
    "slovenian": "sl",
    "slovak": "sk",
    "croatian": "hr",
    "serbian": "sr",
    "bulgarian": "bg",
    "lithuanian": "lt",
    "latvian": "lv",
    "estonian": "et",
    "icelandic": "is",
}

LANG_CODE_TO_NAME = {code: name.capitalize() for name, code in LANGUAGES.items()}
LANG_NAME_MAPPING = {"mandarin": "chinese"}

# Additional MoE language IDs used by multilingual locale metadata. Existing
# language names/codes remain stable for older configurations.
LANG_CODE_TO_NAME.update(
    {
        "am": "Amharic",
        "ast": "Asturian",
        "az": "Azerbaijani",
        "be": "Belarusian",
        "bs": "Bosnian",
        "ceb": "Cebuano",
        "ckb": "Central Kurdish",
        "dv": "Dhivehi",
        "dz": "Dzongkha",
        "ff": "Fulah",
        "fil": "Filipino",
        "fj": "Fijian",
        "ga": "Irish",
        "ha": "Hausa",
        "ht": "Haitian Creole",
        "hy": "Armenian",
        "ig": "Igbo",
        "jv": "Javanese",
        "ka": "Georgian",
        "kam": "Kamba",
        "kea": "Kabuverdianu",
        "kk": "Kazakh",
        "km": "Khmer",
        "ky": "Kyrgyz",
        "lb": "Luxembourgish",
        "lg": "Ganda",
        "ln": "Lingala",
        "lo": "Lao",
        "luo": "Luo",
        "mg": "Malagasy",
        "mi": "Maori",
        "mk": "Macedonian",
        "mn": "Mongolian",
        "mt": "Maltese",
        "my": "Burmese",
        "nb": "Norwegian",
        "ne": "Nepali",
        "nso": "Northern Sotho",
        "ny": "Chichewa",
        "oc": "Occitan",
        "om": "Oromo",
        "ps": "Pashto",
        "rn": "Kirundi",
        "rw": "Kinyarwanda",
        "sd": "Sindhi",
        "sn": "Shona",
        "so": "Somali",
        "su": "Sundanese",
        "tg": "Tajik",
        "ti": "Tigrinya",
        "tk": "Turkmen",
        "tn": "Tswana",
        "tpi": "Tok Pisin",
        "umb": "Umbundu",
        "uz": "Uzbek",
        "wo": "Wolof",
        "xh": "Xhosa",
        "yo": "Yoruba",
        "zu": "Zulu",
    }
)
LANGUAGE_ID_ALIASES = {
    "cjy": "zh",
    "cmn": "zh",
    "hsn": "zh",
    "in": "id",
    "iw": "he",
    "nan": "zh",
    "wuu": "zh",
    "zho": "zh",
}
LOCALE_LANGUAGE_NAMES = {"zh-hk": "Cantonese"}
LANG_NAME_TO_NAME = {name.casefold(): name for name in LANG_CODE_TO_NAME.values()}
LANG_NAME_TO_NAME.update({"norwegian bokmål": "Norwegian Bokmål", "nepali (macrolanguage)": "Nepali (macrolanguage)"})


def _single_language_name(lang):
    lang = LANG_NAME_MAPPING.get(lang, lang)
    if lang in LOCALE_LANGUAGE_NAMES:
        return LOCALE_LANGUAGE_NAMES[lang]
    if lang in LANGUAGES:
        return lang.capitalize()
    if lang in LANG_NAME_TO_NAME:
        return LANG_NAME_TO_NAME[lang]
    base = lang.split("-", 1)[0]
    base = LANGUAGE_ID_ALIASES.get(base, base)
    return LANG_CODE_TO_NAME.get(base, lang.capitalize())


def split_languages(lang):
    """Keep known multiword names atomic while retaining code-switch syntax."""
    if not lang:
        return []
    lang = lang.strip().casefold()
    if lang in LANG_NAME_TO_NAME:
        return [lang]
    return [part for part in re.split(r"[_\s]+", lang) if part]


def get_language_name(lang):
    """Resolve names, base IDs, hyphenated locales, or code-switch identifiers.

    Exact locale exceptions (zh-HK -> Cantonese) precede base-language lookup.
    Multiword names such as Tok Pisin remain a single language. Underscores and
    whitespace still separate code-switch IDs, e.g. en_fr or English French.
    """
    if not lang or not lang.strip():
        return "Unknown"
    return " ".join(_single_language_name(part) for part in split_languages(lang))


def get_language_code(lang):
    """Convert any language identifier to its ISO code. e.g. "German" -> "de", "de" -> "de".

    Mixed / code-switch identifiers separated by ``_`` or whitespace are resolved
    per component and rejoined with ``_``, e.g. "English Chinese" -> "en_zh".
    """
    lang = lang.lower()
    parts = re.split(r"[_\s]+", lang.strip())
    if len(parts) > 1:
        return "_".join(_single_language_code(part) for part in parts if part)
    return _single_language_code(lang)


def _single_language_code(lang):
    if lang in LANG_CODE_TO_NAME:
        return lang
    lang = LANG_NAME_MAPPING.get(lang, lang)
    return LANGUAGES.get(lang, lang)
