import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache

import nltk
from rapidfuzz.distance import Levenshtein
from wordfreq import zipf_frequency

TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.'’\-][A-Za-z0-9]+)*")
NAME_TITLES = {"doctor", "dr", "mr", "mrs", "ms", "prof", "professor", "sir"}
COMMON = set(
    (
        "a an the and or but if then than as at by for from in into of on to with is are was were be been being am "
        "do does did have has had it its this that these those i me my we our you your he him his she her they them "
        "their who what which where when why how not no yes so very just also can could may might must shall should "
        "will would up out over under all any each some such other same more most less few many much about between "
        "through during before after there here one two three four five six seven eight nine ten zero s t ll re ve "
        "d m don isn aren wasn weren"
    ).split()
)
BAD = {"inaudible", "unintelligible", "crosstalk", "laughing", "laughter", "noise", "silence", "redacted", "unk"}
ORGANIZATIONS = {
    "inc",
    "corp",
    "corporation",
    "company",
    "group",
    "bank",
    "university",
    "limited",
    "ltd",
    "ag",
    "llc",
    "association",
    "institute",
}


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
            while forms and surface(forms[0]) in NAME_TITLES:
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
            if rule == "R3" and (
                term in BAD | NAME_TITLES | {"blood", "therapies"}
                or (not name_alias and (term in COMMON or (zipf(term) >= 4 and not acronym and not alphanumeric)))
            ):
                return
        occurrences[(term, selected[-1].end())] = term

    for token in tokens:
        form = token.group()
        word = surface(form)
        if (
            form[0].isupper()
            or zipf(word) < 3.5
            or (any(char.isalpha() for char in form) and any(char.isdigit() for char in form))
        ):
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
                    gap = text[tokens[end - 1].end() : token.start()]
                    previous = tokens[end - 1].group()
                    abbreviation = surface(previous) in NAME_TITLES or len(previous) == 1
                    if not re.fullmatch(r"\s*", gap) and not (abbreviation and re.fullmatch(r"\s*\.\s*", gap)):
                        break
                if surface(token.group()) in COMMON and end > cursor:
                    break
                end += 1
            if end - cursor >= 2:
                selected = tokens[cursor:end]
                add(selected)
                name = [token for token in selected if surface(token.group()) not in NAME_TITLES]
                if 2 <= len(name) <= 3 and not any(
                    surface(token.group()) in ORGANIZATIONS or token.group().isupper() for token in name
                ):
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
            if (
                abs(len(compact) - len(other_compact)) <= 1
                and Levenshtein.distance(compact, other_compact, score_cutoff=1) <= 1
            ):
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


RULES = ("R2", "R4", "R4P1", "R4P2", "R4P3", "R5", "R6")
TITLE_EXPANSIONS = {"dr": "doctor", "mr": "mister", "mrs": "missus", "ms": "miss", "prof": "professor"}
NUMBER_WORDS = set(
    (
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
        "million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth"
    ).split()
)
LINKS = {"of", "for", "and"}
FILLERS = {"uh", "um", "hmm", "hm", "ah", "oh", "okay", "ok", "yeah", "yep", "nope", "er", "eh"}


@lru_cache(maxsize=16384)
def word_candidates(text, threshold, base_rule="r4"):
    selected = Counter()

    def add(term):
        for alias in normalization_inputs(term):
            for match in TOKEN.finditer(alias.replace("-", " ")):
                word = surface(match.group())
                if word not in COMMON | BAD | NUMBER_WORDS | FILLERS and any(char.isalpha() for char in word):
                    selected[word] += 1

    baseline = candidates(text, "R2") if base_rule == "r4" else extract(text, "r6")["R6"]
    for term in baseline:
        add(term)
    for match in TOKEN.finditer(text):
        word = surface(match.group())
        if zipf(word) < threshold:
            add(word)
    return selected


@lru_cache(maxsize=1)
def noun_lexicon():
    try:
        return {word for word in nltk.corpus.wordnet.all_lemma_names(pos="n") if "_" not in word}
    except LookupError as error:
        raise RuntimeError("R6 requires NLTK wordnet; set NLTK_DATA") from error


@lru_cache(maxsize=131072)
def normalization_inputs(term):
    forms = {term}
    stripped = re.sub(
        r"\b([A-Za-z]+)[’\x27]s\b",
        lambda match: match.group(1) if match.group(1).lower() not in COMMON else match.group(),
        term,
    )
    forms.add(stripped)
    words = stripped.split()
    if words and words[0].lower().rstrip(".") in TITLE_EXPANSIONS:
        forms.add(" ".join([TITLE_EXPANSIONS[words[0].lower().rstrip(".")], *words[1:]]))
    forms.add(stripped.replace("-", " "))
    return sorted(forms)


@lru_cache(maxsize=16384)
def extract(text, rule="r6"):
    if rule in {"r4w40", "r4w45", "r6w40", "r6w45"}:
        return {"R2": Counter(), rule.upper(): word_candidates(text, 4.0 if rule.endswith("40") else 4.5, rule[:2])}
    baseline = candidates(text, "R2")
    tokens = list(TOKEN.finditer(text))
    words = [token.group() for token in tokens]
    normalized = baseline.copy()
    for start, word in enumerate(words):
        if word.lower() in NUMBER_WORDS or word.isdecimal():
            end = start + 1
            while (
                end < len(words) and end - start < 8 and (words[end].lower() in NUMBER_WORDS or words[end].isdecimal())
            ):
                end += 1
            normalized[" ".join(words[start:end]).lower()] += 1
    if rule == "r4":
        return {"R2": baseline, "R4": normalized}
    try:
        tagged = nltk.pos_tag(words)
    except LookupError as error:
        raise RuntimeError("R6 requires NLTK averaged_perceptron_tagger_eng and wordnet; set NLTK_DATA") from error
    noun_phrases = normalized.copy()
    linked_phrases = normalized.copy()
    additions = {name: normalized.copy() for name in ("R4P1", "R4P2", "R4P3")}
    for start in range(len(words)):
        for end in range(start + 1, min(len(words), start + 8) + 1):
            selected = tagged[start:end]
            if any(
                not re.fullmatch(r"\s*", text[tokens[index - 1].end() : tokens[index].start()])
                for index in range(start + 1, end)
            ):
                break
            if any(word.lower() in BAD for word, tag in selected):
                continue
            term = " ".join(words[start:end]).lower()
            noun_end = selected[-1][1].startswith("NN")
            noun_start = selected[0][1].startswith(("NN", "JJ")) or selected[0][1] in {"VBG", "VBN"}
            noun_only = all(tag.startswith(("NN", "JJ")) or tag in {"CD", "VBG", "VBN"} for word, tag in selected)
            if end - start <= 5 and noun_end and noun_only:
                noun_phrases[term] += 1
                for name, maximum in (("R4P1", 2), ("R4P2", 2), ("R4P3", 3)):
                    if 2 <= end - start <= maximum:
                        additions[name][term] += 1
            linked = all(
                tag.startswith(("NN", "JJ")) or tag in {"CD", "VBG", "VBN"} or word.lower() in LINKS
                for word, tag in selected
            )
            if noun_start and noun_end and linked and any(word.lower() in LINKS for word, tag in selected):
                linked_phrases[term] += 1
                if words[start][0].isupper() and words[end - 1][0].isupper():
                    for selected_additions in additions.values():
                        selected_additions[term] += 1
    linked_phrases |= noun_phrases
    for word in words:
        lower = word.lower()
        if lower not in COMMON | BAD and lower in noun_lexicon():
            linked_phrases[lower] += 1
            for name, threshold in (("R4P2", 4.0), ("R4P3", 4.5)):
                if zipf(lower) < threshold:
                    additions[name][lower] += 1
    return {"R2": baseline, "R4": normalized, "R5": noun_phrases, "R6": linked_phrases, **additions}


@lru_cache(maxsize=1024)
def display_map(text):
    tokens = list(TOKEN.finditer(text))
    result = {}
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + 8) + 1):
            term = " ".join(token.group().lower().replace("’", "\x27").strip(".") for token in tokens[start:end])
            if term not in result:
                result[term] = text[tokens[start].start() : tokens[end - 1].end()]
    return result


def shown(term, text):
    return display_map(text).get(term, term)


@lru_cache(maxsize=1024)
def last_positions(text):
    tokens = list(TOKEN.finditer(text))
    result = {}
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + 8) + 1):
            term = " ".join(surface(token.group()) for token in tokens[start:end])
            result[term] = tokens[end - 1].end()
    return result


@dataclass(frozen=True)
class Hotword:
    key: str
    display: str
    forms: tuple[str, ...]

    @property
    def rendered(self):
        return " / ".join(f"*{form}*" for form in self.forms)


@lru_cache(maxsize=131072)
def hotword(term, display):
    forms = [display]
    for alias in normalization_inputs(term):
        if alias.casefold() not in {form.casefold() for form in forms}:
            forms.append(alias)
    return Hotword(term, display, tuple(forms))


class RuleSelector:
    """Use frozen R2 representatives plus R4/R6 additions, ordered by latest occurrence."""

    def __init__(self, rule, max_history):
        self.rule = "r6w40" if rule == "r6w" else rule
        self.max_history = max_history
        self.responses = deque()
        self.neighbours = defaultdict(set)
        self.buckets = defaultdict(set)
        self.counts = Counter()
        self.active = Counter()
        self.recency = {}
        self.baseline_recency = {}
        self.sources = {}
        self.position = 0

    def observe(self, transcript):
        if len(self.responses) == self.max_history:
            _, expired_baseline, expired = self.responses.popleft()
            self.counts.subtract(expired_baseline)
            self.active.subtract(expired)
            for term in expired_baseline:
                if self.counts[term] <= 0:
                    del self.counts[term]
                    self.baseline_recency.pop(term)
            for term in expired:
                if self.active[term] <= 0:
                    del self.active[term]
                    self.recency.pop(term)
                    self.sources.pop(term)
        extracted = extract(transcript, self.rule)
        baseline = extracted["R2"]
        for term in baseline:
            compact = term.replace(" ", "")
            bucket = self.buckets[compact[:1], len(term.split())]
            if term in bucket:
                continue
            for other in bucket:
                other_compact = other.replace(" ", "")
                if min(len(compact), len(other_compact)) >= 5 and abs(len(compact) - len(other_compact)) <= 1:
                    if Levenshtein.distance(compact, other_compact, score_cutoff=1) <= 1:
                        self.neighbours[term].add(other)
                        self.neighbours[other].add(term)
            bucket.add(term)
        selected = extracted[self.rule.upper()]
        self.responses.append((self.position, baseline, selected))
        self.counts.update(baseline)
        self.active.update(selected)
        self.baseline_recency.update({term: self.position for term in baseline})
        positions = last_positions(transcript)
        if self.rule[2:3] == "w":
            for match in TOKEN.finditer(transcript):
                for alias in normalization_inputs(surface(match.group())):
                    for word in TOKEN.findall(alias.replace("-", " ")):
                        positions[surface(word)] = match.end()
        for term in selected:
            self.recency[term] = (self.position, positions.get(term, -1))
            self.sources[term] = transcript
        self.position += 1

    def entries(self):
        selected = rank_table(self.counts, self.baseline_recency, self.neighbours, 1)
        selected += sorted(set(self.active) - set(self.counts))
        ordered = sorted(selected, key=lambda value: (self.recency[value], value), reverse=True)
        return tuple(hotword(term, shown(term, self.sources[term])) for term in ordered)
