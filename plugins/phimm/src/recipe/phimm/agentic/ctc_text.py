"""Spoken-form English for the frozen character CTC judge only.

Keep this conversion separate from official ASR scoring normalization.
"""

import re
import unicodedata


def spoken_ctc_text(text: str) -> str:
    from num2words import num2words

    def number(value: str, *, year: bool = False) -> str:
        value = value.replace(",", "")
        sign = "minus " if value.startswith("-") else ""
        value = value.lstrip("+-")
        if "." in value:
            whole, fraction = value.split(".")
            return sign + num2words(int(whole or 0)) + " point " + " ".join(num2words(int(c)) for c in fraction)
        n = int(value)
        return sign + num2words(n, to="year" if year and 1900 <= n <= 2099 else "cardinal")

    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    # Normalize grouped thousands before matching decimals/currency/percentages.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    quarters = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
    text = re.sub(r"\bQ([1-4])\b", lambda m: quarters[m[1]] + " quarter", text, flags=re.I)
    text = re.sub(r"\b([1-4])Q\b", lambda m: quarters[m[1]] + " quarter", text, flags=re.I)
    text = re.sub(
        r"([$£€])\s*([+-]?\d+(?:\.\d+)?)\s*(thousand|million|billion|trillion)?\b",
        lambda m: (
            number(m[2]) + (" " + m[3] if m[3] else "") + " " + {"$": "dollars", "£": "pounds", "€": "euros"}[m[1]]
        ),
        text,
        flags=re.I,
    )
    text = re.sub(r"([+-]?\d+(?:\.\d+)?)\s*%", lambda m: number(m[1]) + " percent", text)
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: num2words(int(m[1]), to="ordinal"), text, flags=re.I)
    text = re.sub(r"(?<!\d)[+-]?\d+(?:\.\d+)?", lambda m: " " + number(m[0], year=True) + " ", text)
    text = text.upper()
    text = re.sub(r"[^A-Z' ]", " ", text)
    return " ".join(text.split())
