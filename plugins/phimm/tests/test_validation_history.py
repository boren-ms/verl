import ast
import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
from recipe.phimm.agentic.context_prompt import ContextPrompt, context_options, context_source
from recipe.phimm.agentic.validation_history import fit_history, render_history


class Chat:
    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages) + "\nassistant:"


@pytest.mark.parametrize("history", [(), ("alpha",), ("alpha", "", "  βeta?\nThird line."), ("", "")])
def test_untrimmed_prompt_is_byte_identical(history):
    messages = [{"role": "system", "content": "System."}, {"role": "user", "content": "<audio> Transcribe."}]
    before = copy.deepcopy(messages)
    context = ContextPrompt("text", max_history=1000)
    for text in history:
        context.observe(text)
    legacy = copy.deepcopy(messages)
    if context.prompt:
        legacy[-1]["content"] += f"\n{context.prompt}"
    expected = Chat().apply_chat_template(legacy)
    render = lambda retained: render_history(messages, Chat(), retained)
    actual_context, actual_text, dropped = fit_history(tuple(context.responses), render, len, 100000)
    assert actual_text.encode("utf-8") == expected.encode("utf-8")
    assert actual_context == context.prompt
    assert dropped == 0
    assert messages == before


def test_budget_retains_maximal_complete_suffix():
    history = ("old words " * 20, "middle words " * 10, "recent words")
    render = lambda retained: render_history([{"role": "user", "content": "Audio"}], Chat(), retained)
    limit = len(render(history[1:])[1])
    context, text, dropped = fit_history(history, render, len, limit)
    assert dropped == 1
    assert (context, text) == render(history[1:])
    assert len(text) <= limit < len(render(history)[1])


def test_budget_can_remove_all_history_but_not_audio():
    render = lambda retained: render_history([{"role": "user", "content": "Audio"}], Chat(), retained)
    empty_length = len(render(())[1])
    assert fit_history(("too long",), render, len, empty_length) == (*render(()), 1)
    with pytest.raises(ValueError, match="without any history"):
        fit_history(("too long",), render, len, empty_length - 1)


@pytest.mark.parametrize(
    "validate,training_context,guarded", [(True, None, True), (True, True, False), (False, None, False)]
)
def test_training_and_greedy_baseline_never_use_validation_guard(validate, training_context, guarded):
    source = Path(__file__).parents[1] / "src/recipe/phimm/agentic/agent_loop.py"
    parsed = ast.parse(source.read_text())
    agent_class = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "ASRAgentLoop")
    method = next(
        node for node in agent_class.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "generate_segments"
    )
    namespace = {"asyncio": asyncio, "context_options": context_options, "context_source": context_source}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    calls = []

    async def generate_row(row, sampling_params, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(response_ids="generated text")

    agent = SimpleNamespace(
        config=SimpleNamespace(
            asr={"context_aware": {"enable": True, "training_source": "generated", "validation_source": "generated"}}
        ),
        tokenizer=SimpleNamespace(decode=lambda response, **kwargs: response),
        _context_prompt=lambda config: ContextPrompt("text", max_history=2),
        generate_row=generate_row,
    )
    asyncio.run(
        namespace["generate_segments"](agent, [{}, {}], {}, validate=validate, training_context=training_context)
    )
    assert all(("previous_history" in call) == guarded for call in calls)
