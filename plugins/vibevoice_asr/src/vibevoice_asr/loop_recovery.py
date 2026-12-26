"""Long-audio repetition-loop recovery ported from the official VibeVoice client.

Source: microsoft/VibeVoice @ 16fb2cb1217c9934a886e1948ffb06120caa2df5,
``vllm_plugin/tests/test_api_auto_recover.py`` (documented in
``docs/vibevoice-vllm-asr.md`` as the recipe for long audio).

Strategy, unchanged from upstream: greedy first. While generating, detect a loop
(a 10+ char pattern repeated 10+ times, or a 2-5 word phrase repeated 10+
times, within the last 400 characters). On a loop, keep the text up to the last
complete segment boundary (``},``) that lies at least 400 characters before
the current end, then continue from that assistant prefix with temperature
0.1 + 0.1 * retry (0.2, 0.3, 0.4) and top_p 0.95. Recovery mode persists for
later attempts. At most 3 retries; if exhausted upstream reports a failure.

Two necessary HF adaptations: the prefix continues the same assistant turn
(prompt tokens + encoded prefix text, i.e. continue-final-message semantics),
and the upstream continuation clean-ups (leading ``[``/``},``/``}``, missing
``"Start":`` key) are applied to the continuation text.
"""

import re

MIN_PATTERN_LEN = 10
MIN_REPEATS = 10
WINDOW = 400
MAX_RETRIES = 3


class RepetitionDetector:
    """Verbatim logic of the upstream detector."""

    def __init__(self, min_pattern_len=MIN_PATTERN_LEN, min_repeats=MIN_REPEATS, window_size=WINDOW):
        self.min_pattern_len = min_pattern_len
        self.min_repeats = min_repeats
        self.window_size = window_size
        self.text = ""

    def check(self):
        if len(self.text) < self.min_pattern_len * self.min_repeats:
            return False, len(self.text)
        window = self.text[-self.window_size :] if len(self.text) > self.window_size else self.text
        for pattern_len in range(self.min_pattern_len, len(window) // self.min_repeats + 1):
            pattern = window[-pattern_len:]
            count = 0
            pos = len(window)
            while pos >= pattern_len:
                if window[pos - pattern_len : pos] == pattern:
                    count += 1
                    pos -= pattern_len
                else:
                    break
            if count >= self.min_repeats:
                repetition_start = len(self.text) - (count * pattern_len)
                good_end = repetition_start + pattern_len if self._is_meaningful(pattern) else repetition_start
                return True, good_end
        words = window.split()
        if len(words) >= self.min_repeats * 2:
            for phrase_len in range(2, 6):
                if len(words) < phrase_len * self.min_repeats:
                    continue
                phrase = " ".join(words[-phrase_len:])
                count = 0
                idx = len(words)
                while idx >= phrase_len:
                    if " ".join(words[idx - phrase_len : idx]) == phrase:
                        count += 1
                        idx -= phrase_len
                    else:
                        break
                if count >= self.min_repeats:
                    repeated_text = (phrase + " ") * count
                    good_end = len(self.text) - len(repeated_text.rstrip()) + len(phrase)
                    return True, max(0, good_end)
        return False, len(self.text)

    @staticmethod
    def _is_meaningful(pattern):
        clean = pattern.strip()
        return bool(clean) and len(set(clean)) >= 3


def safe_boundary(text, max_pos):
    """Last ``},`` boundary before ``max_pos`` (upstream ``_find_safe_print_boundary``)."""
    pos = text[:max_pos].rfind("},")
    return pos + 2 if pos != -1 else 0


def clean_continuation(new_text):
    """Upstream continuation clean-ups applied when a prefix exists."""
    stripped = new_text.lstrip()
    if stripped.startswith("[{"):
        new_text = stripped[1:]
    elif stripped.startswith("["):
        new_text = stripped[1:]
    elif stripped.startswith("},"):
        new_text = stripped[2:]
    elif stripped.startswith("}") and not stripped.startswith("}]"):
        new_text = stripped[1:]
    malformed = re.match(r'^\{"(\d+\.?\d*),', new_text)
    if malformed:
        new_text = '{"Start":' + malformed.group(1) + "," + new_text[malformed.end() :]
    return new_text


class LoopState:
    """Tracks the upstream "user-visible" safe prefix during one attempt."""

    def __init__(self, accumulated):
        self.accumulated = accumulated
        self.safe_len = len(accumulated)
        self.detector = RepetitionDetector()
        self.loop = False

    def update(self, new_text):
        if self.accumulated and new_text:
            new_text = clean_continuation(new_text)
        full = self.accumulated + new_text
        self.detector.text = full
        looping, _ = self.detector.check()
        if looping:
            self.loop = True
            return full, True
        boundary = safe_boundary(full, max(0, len(full) - WINDOW))
        if boundary > self.safe_len:
            self.safe_len = boundary
        return full, False


def prefix_token_ids(tokenizer, ids, target_text):
    """Longest token prefix whose decoded text is a prefix of ``target_text``.

    Upstream continues from text; with HF we continue from the model's own
    tokens so the continuation is token-exact. The safe ``},`` boundary can fall
    inside a merged token such as ``"},`` (or inside a multi-byte character), so
    the cut moves back to the nearest clean token boundary at or before it;
    re-encoding the text there makes the model re-emit ``"},``.
    Returns ``(token_prefix, decoded_text)``.
    """
    lo, hi = 0, len(ids)
    while lo < hi:  # largest k with decoded length <= target length
        mid = (lo + hi + 1) // 2
        if len(tokenizer.decode(ids[:mid], skip_special_tokens=True)) <= len(target_text):
            lo = mid
        else:
            hi = mid - 1
    for k in range(lo, -1, -1):
        text = tokenizer.decode(ids[:k], skip_special_tokens=True)
        if target_text.startswith(text):
            return ids[:k], text
    return [], ""


def generate_with_recovery(
    model, tokenizer, batch, *, max_new_tokens, eos_token_id, pad_token_id, check_every=8, progress_reset=False, max_attempts=32
):
    """Run the upstream recovery loop with an HF model on one recording.

    With ``progress_reset`` (not upstream), a retry whose safe prefix grows past
    the previous one resets the retry budget, so at most ``MAX_RETRIES``
    consecutive retries without progress are allowed, and ``max_attempts``
    bounds the total. Temperatures stay 0.2/0.3/0.4.

    Returns ``(text, truncated, total_generated_tokens, recovery_log)``.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    prompt_ids = batch["input_ids"]
    acc_ids = []
    accumulated = ""
    retry = 0
    recovery = False
    total_tokens = 0
    log = []
    attempts = 0
    while retry <= MAX_RETRIES and attempts < max_attempts:
        attempts += 1
        extra = torch.tensor([acc_ids], dtype=prompt_ids.dtype, device=prompt_ids.device).reshape(1, -1)
        inputs = dict(batch)
        inputs["input_ids"] = torch.cat([prompt_ids, extra], dim=1)
        inputs["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(extra)], dim=1)
        inputs["acoustic_input_mask"] = torch.cat(
            [batch["acoustic_input_mask"], torch.zeros_like(extra, dtype=torch.bool)], dim=1
        )
        start = inputs["input_ids"].shape[1]
        state = LoopState(accumulated)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                n = input_ids.shape[1] - start
                looping = False
                if n and n % check_every == 0:
                    text = tokenizer.decode(input_ids[0, start:], skip_special_tokens=True)
                    _, looping = state.update(text)
                return torch.full((input_ids.shape[0],), looping, dtype=torch.bool, device=input_ids.device)

        if recovery:
            sampling = dict(do_sample=True, temperature=0.1 + 0.1 * retry, top_p=0.95)
        else:
            sampling = dict(do_sample=False)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                stopping_criteria=StoppingCriteriaList([Stop()]),
                **sampling,
            )
        tokens = out[0, start:].tolist()
        if eos_token_id in tokens:
            tokens = tokens[: tokens.index(eos_token_id) + 1]
        total_tokens += len(tokens)
        full, looping = state.update(tokenizer.decode(tokens, skip_special_tokens=True))
        entry = {"n": attempts, "attempt": retry, "recovery": recovery, "prefix_chars": len(accumulated), "tokens": len(tokens)}
        if not looping:
            truncated = len(tokens) >= max_new_tokens and eos_token_id not in tokens
            log.append({**entry, "loop": False, "truncated": truncated})
            return full, truncated, total_tokens, log
        target = full[: state.safe_len]
        ids, kept = prefix_token_ids(tokenizer, acc_ids + tokens, target)
        log.append({**entry, "loop": True, "safe_chars": len(target), "kept_chars": len(kept)})
        progressed = len(kept) > len(accumulated)
        acc_ids, accumulated = ids, kept
        recovery = True
        retry = 1 if progress_reset and progressed else retry + 1
    # Upstream reports failure here. Keep the last safe prefix (all emitted
    # complete segments) so the recording is still scored, and flag it.
    log.append({"exhausted": True, "kept_chars": len(accumulated)})
    return accumulated, True, total_tokens, log
