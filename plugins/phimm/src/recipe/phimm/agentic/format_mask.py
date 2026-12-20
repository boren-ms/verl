"""Optional format-header masking for ASR policy training."""

import re

DEFAULT_FORMAT_HEADER_REGEX = r"(?:<src=[^>\n]+><tgt=[^>\n]+>[^\S\n]*\n)?<(?:VERBATIM|READABLE|LEXICAL)>\n?"
_MAX_FORMAT_TOKENS = 64


def format_header_split(tokenizer, response_ids, header_regex=DEFAULT_FORMAT_HEADER_REGEX) -> tuple[int, str]:
    """Return the header token count and body text carried by its last token."""
    pattern = re.compile(header_regex)
    best = (0, "", 0)
    for token_count in range(1, min(len(response_ids), _MAX_FORMAT_TOKENS) + 1):
        text = tokenizer.decode(list(response_ids[:token_count]), skip_special_tokens=False)
        match = pattern.match(text)
        if match is None:
            continue
        if match.end() == len(text):
            best = (token_count, "", match.end())
            continue
        if match.end() > best[2]:
            best = (token_count, text[match.end() :], match.end())
        break
    return best[0], best[1]


def training_response_mask(config, tokenizer, response_ids, *, validate):
    """Keep default masks unchanged; optionally mask training-only format tokens."""
    response_mask = [1] * len(response_ids)
    options = (config.get("opd", {}) if hasattr(config, "get") else getattr(config, "opd", {})) or {}
    if validate or not options.get("mask_format_tokens", False):
        return response_mask, {}
    format_len, leftover = format_header_split(
        tokenizer, response_ids, options.get("format_header_regex", DEFAULT_FORMAT_HEADER_REGEX)
    )
    response_mask[:format_len] = [0] * format_len
    return response_mask, {"asr_format_len": format_len, "asr_format_leftover": leftover}
