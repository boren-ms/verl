"""单词表覆盖的冻结审计口径，不参与候选构造。"""

import re


def content_words(text):
    from recipe.phimm.agentic.hotword_rules import COMMON, FILLERS

    words = text.split()
    if len(words) <= 1:
        return set(words)
    return {word for word in words if word not in COMMON | FILLERS and re.search(r"[a-z]", word)} or set(words)


def coverage(text, forms, relaxed=False):
    words = content_words(text)
    if not words:
        return False
    found = len(words & forms)
    return found * 2 >= len(words) if relaxed else found == len(words)
