"""Build ASR context prompts from the current trajectory's generated text."""

import copy
import re
import unicodedata
from collections import deque
from collections.abc import Sequence

from recipe.phimm.reward.asr_response import get_hyp_text

DEFAULT_CONTEXT_MODE = "text"
DEFAULT_MAX_BIAS_TERMS = -1
CONTEXT_MODES = {DEFAULT_CONTEXT_MODE, "bias"}
BIAS_TOKEN_LIMIT = 4096


class BiasPrompt(str):
    """Rendered bias text with oldest-last entries available for budget pruning."""

    def __new__(cls, entries, prefix=None, dropped=0, bias_format="verl"):
        context = ", ".join(entry.rendered for entry in entries)
        text = ""
        if context:
            text = (
                f"{prefix} {context}".strip()
                if prefix is not None
                else (
                    f"Pay extra attention to the following {'phrases' if bias_format == 'moe' else 'phrases/words'}:"
                    f" {context}."
                )
            )
        instance = super().__new__(cls, text)
        instance.entries = entries
        instance.prefix = prefix
        instance.dropped = dropped
        instance.bias_format = bias_format
        return instance

    def drop_oldest(self):
        return BiasPrompt(self.entries[:-1], self.prefix, self.dropped + 1, self.bias_format)

    def fit(self, measure, limit):
        if measure(self) <= limit:
            return self
        lower, upper = 0, len(self.entries)
        while lower < upper:
            middle = (lower + upper + 1) // 2
            candidate = BiasPrompt(
                self.entries[:middle], self.prefix, self.dropped + len(self.entries) - middle, self.bias_format
            )
            if measure(candidate) <= limit:
                lower = middle
            else:
                upper = middle - 1
        return BiasPrompt(self.entries[:lower], self.prefix, self.dropped + len(self.entries) - lower, self.bias_format)


def append_context(messages, context, bias_format="verl"):
    """Append history, optionally joining post-audio hints in MoE training format."""
    if bias_format not in {"verl", "moe"}:
        raise ValueError("asr.context_aware.bias_format must be verl or moe")
    if not context and bias_format == "verl":
        return messages
    messages = copy.deepcopy(messages)
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        if bias_format == "moe":
            content = message["content"]
            if not isinstance(content, str) or content.count("<audio>") != 1:
                raise ValueError("MoE bias format requires a user prompt with exactly one <audio> marker")
            instruction, _, hints = content.partition("<audio>")
            suffix = " ".join(part.strip() for part in (*hints.splitlines(), str(context)) if part.strip())
            message["content"] = f"{instruction}<audio>" + (f"\n{suffix}" if suffix else "")
        else:
            message["content"] += f"\n{context}"
        return messages
    raise ValueError("ASR previous context requires a user prompt")


def context_options(asr_config):
    """Read nested options or a legacy boolean context flag."""
    options = asr_config.get("context_aware", False)
    if isinstance(options, bool):
        return {"enable": options}
    return options


def context_source(options, *, training, global_steps=None):
    """Return the context source for one decode: none, reference or generated."""
    if not options.get("enable", False):
        return "none"
    source_key = "training_source" if training else "validation_source"
    field = f"asr.context_aware.{source_key}"
    schedule = options.get(source_key, "generated" if training else None)
    if schedule is None or isinstance(schedule, str):
        return _normalize_source(schedule, field=field)
    if not isinstance(schedule, Sequence) or not schedule:
        raise ValueError(f"{field} must be a source or a non-empty phase list")
    minimum_step = 1 if training else 0
    if isinstance(global_steps, bool) or not isinstance(global_steps, int) or global_steps < minimum_step:
        step_kind = "positive" if training else "non-negative"
        raise ValueError(f"A phased {field} requires a {step_kind} prompt global_steps")
    starts = [phase["start_step"] for phase in schedule]
    if (
        any(isinstance(start, bool) or not isinstance(start, int) for start in starts)
        or starts[0] != 1
        or any(current <= previous for previous, current in zip(starts, starts[1:], strict=False))
    ):
        raise ValueError(f"{field} start_step values must start at 1 and increase")
    sources = [_normalize_source(phase["source"], field=field) for phase in schedule]
    # Initial validation at step zero uses the first phase of the same one-based schedule.
    step = max(1, global_steps)
    return next(source for start, source in zip(reversed(starts), reversed(sources), strict=True) if start <= step)


def _normalize_source(source, *, field):
    if source is None or (isinstance(source, str) and source.lower() == "none"):
        return "none"
    if not isinstance(source, str) or source not in {"generated", "reference"}:
        raise ValueError(f"{field} must be none, generated or reference")
    return source


# English function words and frequent conversational words. Recipes
# can extend this list for their language or domain without changing code.
COMMON_WORDS = frozenset(
    """
a about actually after again all also am an and any are as at back be because been before being
between both but by can could did do does doing done down each even every first for from get gets
getting give go goes going good got had has have having he her here him his how i if in into is it
its just know last let like look lot made make many may me mean might more most much must my need
never new next no not now of off okay on once one only or other our out over really right said same
say see she should so some still such take tell than that the their them then there these they thing
things think this those through time to too two up us use very want was way we well went were
what when where which who why will with would yeah yes yet you your
ain't aren't can't couldn't didn't doesn't don't hadn't hasn't haven't he's here's i'd i'll i'm i've
isn't it's let's that's there's they're they've wasn't we're we've weren't what's won't wouldn't
you'd you'll you're you've thank thanks gonna wanna today tomorrow yesterday
able across almost along already always another anything anywhere around aside away became become
becomes becoming began begin begins behind below beside beyond bit bring brings brought came comes
coming consider considering continue continued continues currently definitely despite different
differently during either else enough especially etc ever everybody everyone everything exactly
example except expect expected expects fairly far feel feels felt few finally find finds fine
following found further generally given gives glad gotten great happens happened hardly help helps
however indeed instead keep keeping keeps kind kinda knew known knows later least left less
likely literally little looking looks mainly maybe means meant meanwhile merely mine moreover
mostly move moved moves moving myself namely nearly neither nevertheless nobody none normally
nothing obviously often ourselves outside overall perhaps please plenty possible probably quite
rather ready real reason recently regardless remember remembered roughly says saying saw seems
seemed seem seen seeing several short simply since slight slightly sorta something sometimes
somewhere soon sorry speak speaking spoken started starting starts stay stayed stays stuff suppose
supposed sure taken takes taking talked talking talks tends terms themselves therefore though
thought thoughts thus together told toward try tried trying twice under unless until upon usually
various versus via wants wanted whatever whenever wherever whether while whoever whole whose
within without wonder wondered working works worked yourself yourselves itself
""".split()
)
WORD = re.compile(r"[^\W_]+(?:(?:['’\-‐‑]|(?<=\d)[.,](?=\d))[^\W_]+)*")
VERSIONED_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-‐‑][0-9][A-Za-z0-9]*(?:\.[0-9][A-Za-z0-9]*)*)+")


def _without_punctuation(term, *, keep_hyphens=False):
    return " ".join(
        "".join(
            character
            for character in word
            if not unicodedata.category(character).startswith("P") or (keep_hyphens and character in "-‐‑")
        )
        for word in term.split()
    )


def _key(word):
    return _without_punctuation(unicodedata.normalize("NFKC", word)).casefold()


COMMON_WORD_KEYS = frozenset(_key(word) for word in COMMON_WORDS)
FILLER_WORD_KEYS = frozenset(
    """
ah ahh ahhh eh ehh er erm ermm hm hmm hmmm huh
mhmm mhm mm mmm mmmm mmhm mmhmm
uh uhh uhhh uhhuh uhuh uhm um umm ummm umhum
""".split()
)


class ContextPrompt:
    """One builder per trajectory; max_history counts previous response turns, including empty ones."""

    def __init__(
        self,
        mode,
        *,
        prefix=None,
        max_history=1,
        max_terms=DEFAULT_MAX_BIAS_TERMS,
        filter_common=True,
        filter_numbers=True,
        filter_fillers=True,
        extra_common_words=(),
        bias_selector="r4",
        bias_format="verl",
        tokenizer=None,
    ):
        if mode not in CONTEXT_MODES:
            raise ValueError(f"Unknown ASR context mode {mode!r}; expected one of {sorted(CONTEXT_MODES)}")
        if prefix is not None and not isinstance(prefix, str):
            raise ValueError("asr.context_aware.prefix must be a string or null")
        if not isinstance(max_history, int) or isinstance(max_history, bool) or max_history < 1:
            raise ValueError("asr.context_aware.max_history must be a positive integer")
        if not isinstance(max_terms, int) or isinstance(max_terms, bool) or (max_terms != -1 and max_terms < 1):
            raise ValueError("asr.context_aware.max_terms must be -1 or a positive integer")
        self.mode = mode
        if bias_selector not in {"r4", "r4p1", "r4p2", "r4p3", "r4w40", "r4w45", "r6", "r6w", "r6w40", "r6w45"}:
            raise ValueError("asr.context_aware.bias_selector must be r4, r4p1/2/3, r4w40/45, r6, r6w or r6w40/45")
        if bias_format not in {"verl", "moe"}:
            raise ValueError("asr.context_aware.bias_format must be verl or moe")
        self.bias_format = bias_format
        self.tokenizer = tokenizer
        self.selector = None
        if mode == "bias":
            from recipe.phimm.agentic.hotword_rules import RuleSelector

            self.selector = RuleSelector(bias_selector, max_history)
        self.entries = ()
        self.terms_dropped = 0
        self.prefix = prefix.strip() if prefix is not None else None
        self.max_history = max_history
        self.responses = deque(maxlen=max_history)
        self.max_terms = max_terms
        self.filter_numbers = filter_numbers
        self.excluded_words = (
            COMMON_WORD_KEYS.union(_key(word) for word in extra_common_words) if filter_common else frozenset()
        )
        if filter_fillers:
            self.excluded_words |= FILLER_WORD_KEYS
        self.history = ""
        self.terms = ()

    @property
    def context(self):
        if self.mode == DEFAULT_CONTEXT_MODE:
            return self.history
        return ", ".join(entry.rendered for entry in self.entries)

    @property
    def prompt(self):
        """Render the instruction and context for appending to a user prompt."""
        if self.mode == "bias":
            return BiasPrompt(self.entries, self.prefix, self.terms_dropped, self.bias_format)
        context = self.context
        if not context:
            return ""
        if self.prefix is not None:
            return f"{self.prefix} {context}".strip()
        if self.mode == DEFAULT_CONTEXT_MODE:
            return f"Previous context: {context}"
        return f"Pay extra attention to the following phrases/words: {context}."

    def observe(self, response):
        transcript = get_hyp_text(response)
        if self.mode == DEFAULT_CONTEXT_MODE:
            self.responses.append(transcript)
            self.history = "\n".join(text for text in self.responses if text)
            # Cap the combined window by whitespace-delimited words while
            # preserving punctuation and spacing within the retained suffix.
            if self.max_terms != -1:
                words = list(re.finditer(r"\S+", self.history))
                if len(words) > self.max_terms:
                    self.history = self.history[words[-self.max_terms].start() :]
            return

        self.selector.observe(transcript)
        entries = self.selector.entries()
        capped = entries if self.max_terms == -1 else entries[: self.max_terms]
        prompt = BiasPrompt(capped, self.prefix, len(entries) - len(capped), self.bias_format)

        def measure(value):
            return (
                len(self.tokenizer.encode(value, add_special_tokens=False)) if self.tokenizer else len(value.encode())
            )

        prompt = prompt.fit(measure, BIAS_TOKEN_LIMIT)
        self.entries = prompt.entries
        self.terms = tuple(entry.display for entry in self.entries)
        self.terms_dropped = prompt.dropped
