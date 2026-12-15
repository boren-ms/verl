import re
from collections import Counter, defaultdict
from functools import lru_cache

from rapidfuzz.distance import Levenshtein
from wordfreq import zipf_frequency


TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.'’\-][A-Za-z0-9]+)*")
TITLES = {"doctor", "dr", "mr", "mrs", "ms", "prof", "professor", "sir"}
COMMON = set("a an the and or but if then than as at by for from in into of on to with is are was were be been being am do does did have has had it its this that these those i me my we our you your he him his she her they them their who what which where when why how not no yes so very just also can could may might must shall should will would up out over under all any each some such other same more most less few many much about between through during before after there here one two three four five six seven eight nine ten zero s t ll re ve d m don isn aren wasn weren".split())
BAD = {"inaudible", "unintelligible", "crosstalk", "laughing", "laughter", "noise", "silence", "redacted", "unk"}
ORGANIZATIONS = {"inc", "corp", "corporation", "company", "group", "bank", "university", "limited", "ltd", "ag", "llc", "association", "institute"}


@lru_cache(maxsize=131072)
def zipf(word):
    return zipf_frequency(word.lower(), "en")


def surface(word):
    return word.lower().replace("’", "'").strip(".")


def candidates(text, rule):
    tokens = list(TOKEN.finditer(text))
    occurrences = {}

    def add(selected, name_alias=False):
        forms = [token.group() for token in selected]
        if rule == "R3":
            while forms and surface(forms[0]) in TITLES:
                forms.pop(0)
            forms = [re.sub(r"['’]s$", "", form, flags=re.I) for form in forms]
        if not forms:
            return
        term = " ".join(surface(form) for form in forms)
        if len(forms) == 1:
            compact = term.replace(".", "").replace("'", "").replace("-", "")
            acronym = forms[0].isupper() and len(compact) >= 2
            alphanumeric = any(char.isalpha() for char in compact) and any(char.isdigit() for char in compact)
            if not any(char.isalpha() for char in compact) or term in BAD or (term in COMMON and not name_alias):
                return
            if rule == "R3" and (term in BAD | TITLES | {"blood", "therapies"} or (not name_alias and (term in COMMON or (zipf(term) >= 4 and not acronym and not alphanumeric)))):
                return
        occurrences[(term, selected[-1].end())] = term

    for token in tokens:
        form = token.group()
        word = surface(form)
        if form[0].isupper() or zipf(word) < 3.5 or (any(char.isalpha() for char in form) and any(char.isdigit() for char in form)):
            add([token])
    if rule != "R1":
        cursor = 0
        while cursor < len(tokens):
            end = cursor
            while end < len(tokens) and end - cursor < 5:
                token = tokens[end]
                if not token.group()[0].isupper():
                    break
                if end > cursor:
                    gap = text[tokens[end - 1].end():token.start()]
                    previous = tokens[end - 1].group()
                    abbreviation = surface(previous) in TITLES or len(previous) == 1
                    if not re.fullmatch(r"\s*", gap) and not (abbreviation and re.fullmatch(r"\s*\.\s*", gap)):
                        break
                if surface(token.group()) in COMMON and end > cursor:
                    break
                end += 1
            if end - cursor >= 2:
                selected = tokens[cursor:end]
                add(selected)
                name = [token for token in selected if surface(token.group()) not in TITLES]
                if 2 <= len(name) <= 3 and not any(surface(token.group()) in ORGANIZATIONS or token.group().isupper() for token in name):
                    add([name[0]], name_alias=True)
                    add([name[-1]], name_alias=True)
            cursor = max(cursor + 1, end)
    return Counter(occurrences.values())


def variant_neighbours(terms):
    buckets = defaultdict(list)
    neighbours = defaultdict(set)
    for term in sorted(terms):
        compact = term.replace(" ", "")
        key = (compact[:1], len(term.split()))
        for other in buckets[key]:
            other_compact = other.replace(" ", "")
            if min(len(compact), len(other_compact)) < 5:
                continue
            if abs(len(compact) - len(other_compact)) <= 1 and Levenshtein.distance(compact, other_compact, score_cutoff=1) <= 1:
                neighbours[term].add(other)
                neighbours[other].add(term)
        buckets[key].append(term)
    return neighbours


def rank_table(counts, last_seen, neighbours, minimum):
    available = {term for term, count in counts.items() if count > 0}
    visited = set()
    winners = []
    for term in sorted(available):
        if term in visited:
            continue
        stack = [term]
        component = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend((neighbours[current] & available) - component)
        visited.update(component)
        winner = min(component, key=lambda value: (-counts[value], -last_seen.get(value, -1), value))
        if counts[winner] >= minimum:
            winners.append(winner)
    return sorted(winners, key=lambda value: (-counts[value], -last_seen.get(value, -1), value))


def contains(sequence, phrase):
    size = len(phrase)
    return bool(size) and any(tuple(sequence[index:index + size]) == phrase for index in range(len(sequence) - size + 1))


def phrase_occurrences(sequence, phrase):
    size = len(phrase)
    return sum(tuple(sequence[index:index + size]) == phrase for index in range(len(sequence) - size + 1)) if size else 0
