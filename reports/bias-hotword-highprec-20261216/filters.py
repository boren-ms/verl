"""纯 CPU 过滤规则；输入只含指定时刻可见的历史计数。"""

import re
from collections import Counter
from functools import lru_cache

from rapidfuzz.distance import Levenshtein

RULES = (
    "R4原表",
    "F1",
    "F2",
    "F3k2",
    "F3k3",
    "F3k4",
    "F4",
    "F1+F4",
    "F2+F4",
    "F3k2+F4",
    "F3k3+F4",
    "F3k4+F4",
    "F2+F3k2+F4",
    "F1+F3k2+F4",
    "F5",
    "F3k2+F4+F5",
    "F2+F3k2+F4+F5",
)


def phrase_count(phrase, tokens):
    words = phrase.split()
    return sum(tokens[index : index + len(words)] == words for index in range(len(tokens) - len(words) + 1))


@lru_cache(maxsize=131072)
def soundex(word):
    word = re.sub("[^a-z]", "", word.lower())
    if not word:
        return ""
    codes = {
        letter: str(index)
        for index, letters in enumerate(("", "bfpv", "cgjkqsxz", "dt", "l", "mn", "r"))
        for letter in letters
    }
    previous = codes.get(word[0], "0")
    output = word[0]
    for letter in word[1:]:
        value = codes.get(letter, "0")
        if value != "0" and value != previous:
            output += value
        previous = value
    return (output + "000")[:4]


@lru_cache(maxsize=262144)
def near_word(left, right):
    if left == right:
        return True
    if min(len(left), len(right)) < 3:
        return False
    distance = Levenshtein.normalized_distance(left, right)
    return distance <= 0.20 or (
        min(len(left), len(right)) >= 4 and distance <= 0.50 and bool(soundex(left)) and soundex(left) == soundex(right)
    )


@lru_cache(maxsize=262144)
def near_phrase(left, right):
    first, second = left.split(), right.split()
    return len(first) == len(second) and all(near_word(a, b) for a, b in zip(first, second, strict=True))


def components(terms, neighbours):
    unseen = set(terms)
    groups = []
    while unseen:
        pending = [min(unseen)]
        group = set()
        while pending:
            term = pending.pop()
            if term in group:
                continue
            group.add(term)
            pending.extend((neighbours.get(term, set()) & unseen) - group)
        unseen -= group
        groups.append(group)
    return groups


def majority(group, history):
    maximum = max((history[term] for term in group), default=0)
    winners = {term for term in group if history[term] == maximum}
    return winners if maximum > 0 and len(winners) == 1 else set()


def render(groups):
    if not groups:
        return ""
    return (
        "Pay extra attention to the following phrases/words: "
        + ", ".join(" / ".join(f"*{form}*" for form in group) for group in groups)
        + "."
    )


def select_all(raw_groups, normalized_groups, neighbours, history, source_support, current_tokens):
    primary = [group[0] for group in normalized_groups]
    clusters = components(primary, neighbours)
    conflict_free = set().union(*(group for group in clusters if len(group) == 1)) if clusters else set()
    winners = set().union(*(majority(group, history) for group in clusters)) if clusters else set()
    current = {token for token in current_tokens if len(token) >= 3 or token.isdigit()}
    selected = {}
    for rule in RULES:
        output = []
        for raw, forms in zip(raw_groups, normalized_groups, strict=True):
            if "F1" in rule and forms[0] not in conflict_free:
                continue
            if "F2" in rule and forms[0] not in winners:
                continue
            threshold = next((value for value in (2, 3, 4) if f"F3k{value}" in rule), 0)
            eligible_forms = forms[:1] if "F4" in rule else forms
            if threshold and max(source_support[form].bit_count() for form in eligible_forms) < threshold:
                continue
            chosen = list(raw[:1] if "F4" in rule else raw)
            kept_forms = forms[:1] if "F4" in rule else forms
            if "F5" in rule and not any(
                near_word(word, token) for form in kept_forms for word in form.split() for token in current
            ):
                continue
            output.append(chosen)
        selected[rule] = output
    return selected, {term: len(group) for group in clusters for term in group}


def count_ngrams(tokens, wanted, lengths):
    result = Counter()
    for length in lengths:
        for start in range(len(tokens) - length + 1):
            phrase = " ".join(tokens[start : start + length])
            if phrase in wanted:
                result[phrase] += 1
    return result
