import re
from typing import TypedDict

_SEGMENT_RE = re.compile(
    r"(?:\A|\n)<src=(?P<src>[^>\n]+)><tgt=(?P<tgt>[^>\n]+)>[^\S\n]*\n"
    r"(?P<text>.*?)(?=\n<src=|\Z)",
    re.DOTALL,
)


class TaskOutputSegment(TypedDict):
    src: str | None
    tgt: str | None
    text: str | None


def _segment(src=None, tgt=None, text=None) -> TaskOutputSegment:
    return {"src": src, "tgt": tgt, "text": text}


def clean_text(text: str) -> str:
    """Remove model markup, unmatched word-edge brackets, and empty punctuation."""
    cleanup_patterns = (
        r"</?foreign_language>",
        r"<nonspeech>",
        r"</?lexical>",
        r"</?verbatim>",
        r"</?readable>",
        r"<sep>",
        r"</?TXT>",
    )
    cleaned = text

    for pattern in cleanup_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()

    cleaned = re.sub(r"(?<!\S)<([^\s<>]+)(?=\s|$)", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\S)([^\s<>]+)>(?=\s|$)", r"\1", cleaned).strip()

    if cleaned in (".", "。"):
        return ""

    return cleaned


def get_asr_text(task_output):
    """Join parsed ASR text segments without modifying their content."""
    return " ".join(segment["text"] for segment in task_output if segment["text"] is not None)


def parse_task_output(solution_str: str, version=None):
    """Parse a 2609 response, preserving malformed text for reward checks.

    Complete language headers and optional ``<TXT>`` tags are supported, as
    is standalone ``<nonspeech>``. An omitted version selects 2609.
    """
    if version is not None and str(version) != "2609":
        raise ValueError(f"ASR reward supports only model version 2609; got {version!r}")
    output = solution_str.strip()
    if output.lower() == "<nonspeech>":
        return [_segment(text="<nonspeech>")]
    segments = []
    pos = 0
    while pos < len(output):
        match = _SEGMENT_RE.match(output, pos)
        if not match:
            segments.append(_segment(text=output[pos:].strip()))
            break
        segments.append(
            _segment(
                src=match.group("src").strip(),
                tgt=match.group("tgt").strip(),
                text=match.group("text").strip(),
            )
        )
        pos = match.end()
    return segments or [_segment()]


def parse_response_outputs(solution_str: str | list[str], version=None) -> list[list[TaskOutputSegment]]:
    """Parse one response or an ordered list, preserving independent boundaries."""
    responses = solution_str if isinstance(solution_str, list) else [solution_str]
    if not responses:
        raise ValueError("ASR reward requires at least one segment response")
    if any(not isinstance(response, str) for response in responses):
        raise TypeError("ASR reward expects a string or a list of strings")
    return [parse_task_output(response, version=version) for response in responses]


def get_hyp_text(solution_str: str | list[str], version=None):
    """Join cleaned text from one response or ordered independent responses."""
    task_outputs = parse_response_outputs(solution_str, version=version)
    cleaned = (clean_text(segment["text"] or "") for output in task_outputs for segment in output)
    return " ".join(filter(None, cleaned))


# Speaker-JSONL responses (diarization models). These helpers are independent
# of the 2609 parser above, which remains the ASR reward default.
class JsonlSegment(TypedDict, total=False):
    language: str | None
    text: str
    format: str
    spk: int
    start: int
    end: int


def _parse_jsonl_line(line: str) -> JsonlSegment:
    import json

    from recipe.phimm.data.speaker_jsonl import is_speaker_segment

    fallback: JsonlSegment = {"language": None, "text": line}
    if not line.lstrip(" \t").startswith("{"):
        return fallback
    try:
        pairs = json.loads(line, object_pairs_hook=list)
    except (ValueError, RecursionError):
        return fallback
    fields = dict(pairs)
    if len(fields) != len(pairs):
        return fallback
    language, text = fields.get("language"), fields.get("text")
    if fields.keys() == {"language", "text"} and isinstance(language, str) and language.strip():
        if isinstance(text, str):
            return {"language": language.strip(), "text": text}
    elif is_speaker_segment(fields, allow_empty_text=True):
        return {"language": None, "format": "speaker_jsonl", **fields}
    elif isinstance(text, str) and not fields.keys() - {"spk", "text", "start", "end"}:
        # A bad timestamp must not turn a readable transcript into JSON syntax
        # for ASR scoring, but the response is not a valid diarization record.
        return {"language": None, "format": "invalid_speaker_jsonl", "text": text}
    return fallback


def is_jsonl_segment(segment: JsonlSegment) -> bool:
    """Check JSONL response syntax independently of language prediction."""
    return segment["language"] is not None or segment.get("format") == "speaker_jsonl"


def parse_jsonl_response(segment_text: str) -> list[JsonlSegment]:
    """Parse JSONL in order, preserving invalid lines as raw text."""
    return [_parse_jsonl_line(line) for line in segment_text.removesuffix("\n").split("\n")]


def parse_jsonl_outputs(solution_str: str | list[str]) -> list[list[JsonlSegment]]:
    """Parse one JSONL response or an ordered list, preserving independent boundaries."""
    responses = solution_str if isinstance(solution_str, list) else [solution_str]
    if not responses:
        raise ValueError("ASR reward requires at least one segment response")
    if any(not isinstance(response, str) for response in responses):
        raise TypeError("ASR reward expects a string or a list of strings")
    return [parse_jsonl_response(segment_text) for segment_text in responses]


def get_jsonl_hyp_text(solution_str: str | list[str]):
    """Join cleaned text from one JSONL response or ordered independent responses."""
    task_outputs = parse_jsonl_outputs(solution_str)
    cleaned = (clean_text(segment["text"]) for output in task_outputs for segment in output)
    return " ".join(filter(None, cleaned))
