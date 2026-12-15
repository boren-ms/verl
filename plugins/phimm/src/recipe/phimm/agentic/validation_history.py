"""Experiment-only validation history budgeting; never used by training."""

import copy


def render_history(messages, chat, history, *, prefix=None, template_kwargs=None):
    context = "\n".join(text for text in history if text)
    if context:
        context = f"{prefix.strip()} {context}".strip() if prefix is not None else f"Previous context: {context}"
        messages = copy.deepcopy(messages)
        for message in reversed(messages):
            if message["role"] == "user":
                message["content"] += f"\n{context}"
                break
        else:
            raise ValueError("ASR previous context requires a user prompt")
    text = chat.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **(template_kwargs or {}))
    return context, text


def fit_history(history, render, count_tokens, limit):
    """Keep the longest complete suffix under an exact prompt token budget."""
    original = render(history)
    if count_tokens(original[1]) <= limit:
        return *original, 0
    empty = render(())
    if count_tokens(empty[1]) > limit:
        raise ValueError("Audio and instructions exceed the prompt limit without any history")
    lower, upper = 1, len(history)
    while lower < upper:
        middle = (lower + upper) // 2
        candidate = render(history[middle:])
        if count_tokens(candidate[1]) <= limit:
            upper = middle
        else:
            lower = middle + 1
    context, text = render(history[lower:])
    if lower and count_tokens(render(history[lower - 1 :])[1]) <= limit:
        raise AssertionError("History suffix was not maximal")
    return context, text, lower
