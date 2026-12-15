import re
from collections import Counter
from functools import lru_cache

import nltk

from collector import BAD, COMMON, TOKEN, candidates


RULES = ("R2", "R4", "R5", "R6")
TITLES = {"dr": "doctor", "mr": "mister", "mrs": "missus", "ms": "miss", "prof": "professor"}
NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth".split())
LINKS = {"of", "for", "and"}


@lru_cache(maxsize=1)
def noun_lexicon():
    return {word for word in nltk.corpus.wordnet.all_lemma_names(pos="n") if "_" not in word}


def normalization_inputs(term):
    forms = {term}
    stripped = re.sub(r"\b([A-Za-z]+)[’\x27]s\b", lambda match: match.group(1) if match.group(1).lower() not in COMMON else match.group(), term)
    forms.add(stripped)
    words = stripped.split()
    if words and words[0].lower().rstrip(".") in TITLES:
        forms.add(" ".join([TITLES[words[0].lower().rstrip(".")], *words[1:]]))
    forms.add(stripped.replace("-", " "))
    return sorted(forms)


@lru_cache(maxsize=16384)
def extract(text):
    baseline = candidates(text, "R2")
    tokens = list(TOKEN.finditer(text))
    words = [token.group() for token in tokens]
    tagged = nltk.pos_tag(words)
    normalized = baseline.copy()
    for start, word in enumerate(words):
        if word.lower() in NUMBER_WORDS or word.isdecimal():
            end = start + 1
            while end < len(words) and end - start < 8 and (words[end].lower() in NUMBER_WORDS or words[end].isdecimal()):
                end += 1
            normalized[" ".join(words[start:end]).lower()] += 1
    noun_phrases = normalized.copy()
    linked_phrases = normalized.copy()
    for start in range(len(words)):
        for end in range(start + 1, min(len(words), start + 8) + 1):
            selected = tagged[start:end]
            if any(not re.fullmatch(r"\s*", text[tokens[index - 1].end():tokens[index].start()]) for index in range(start + 1, end)):
                break
            if any(word.lower() in BAD for word, tag in selected):
                continue
            term = " ".join(words[start:end]).lower()
            noun_end = selected[-1][1].startswith("NN")
            noun_start = selected[0][1].startswith(("NN", "JJ")) or selected[0][1] in {"VBG", "VBN"}
            noun_only = all(tag.startswith(("NN", "JJ")) or tag in {"CD", "VBG", "VBN"} for word, tag in selected)
            if end - start <= 5 and noun_end and noun_only:
                noun_phrases[term] += 1
            linked = all(tag.startswith(("NN", "JJ")) or tag in {"CD", "VBG", "VBN"} or word.lower() in LINKS for word, tag in selected)
            if noun_start and noun_end and linked and any(word.lower() in LINKS for word, tag in selected):
                linked_phrases[term] += 1
    linked_phrases |= noun_phrases
    for word in words:
        lower = word.lower()
        if lower not in COMMON | BAD and lower in noun_lexicon():
            linked_phrases[lower] += 1
    return {"R2": baseline, "R4": normalized, "R5": noun_phrases, "R6": linked_phrases}


@lru_cache(maxsize=1024)
def display_map(text):
    tokens = list(TOKEN.finditer(text))
    result = {}
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + 8) + 1):
            term = " ".join(token.group().lower().replace("’", "\x27").strip(".") for token in tokens[start:end])
            if term not in result:
                result[term] = text[tokens[start].start():tokens[end - 1].end()]
    return result


def shown(term, text):
    return display_map(text).get(term, term)
