"""Check ASR feature reuse without starting Ray or importing the GPU runtime."""

import asyncio
import re
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from omegaconf import OmegaConf


@pytest.fixture
def agent_loop(monkeypatch):
    import ray

    import recipe.phimm
    import recipe.phimm.utils.audio  # Import TransferQueue before replacing ray.remote below.

    class Output(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.metrics = SimpleNamespace(**self.metrics)

    class WorkerBase:
        async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
            return prompt

    @contextmanager
    def timer(name, metrics):
        yield
        metrics[name] = 0.0

    # Isolate only the runtime boundaries; execute the production ASR methods.
    dependencies = {
        "verl.experimental.agent_loop.agent_loop": {
            "AgentLoopBase": object,
            "AgentLoopOutput": Output,
            "DictConfigWrap": lambda config: config,
            "register": lambda name: lambda cls: cls,
        },
        "verl.trainer.ppo.v1.agent_loop_tq": {
            "AgentLoopManagerTQ": object,
            "AgentLoopWorkerTQBase": WorkerBase,
        },
        "verl.utils.profiler": {"simple_timer": timer},
    }
    with monkeypatch.context() as context:
        context.setattr(ray, "remote", lambda cls: cls)
        for name, attributes in dependencies.items():
            module = ModuleType(name)
            module.__dict__.update(attributes)
            context.setitem(sys.modules, name, module)
        return runpy.run_path(str(Path(recipe.phimm.__file__).parent / "agentic/agent_loop.py"))


@pytest.mark.parametrize("validate", [False, True])
def test_generation_reuses_features_for_actor(agent_loop, validate):
    audio = (object(), 16000)
    features = {
        "input_audio_embeds": torch.arange(80 * 16).reshape(1, 16, 80).float(),
        "audio_attention_mask": torch.ones(1, 16, dtype=torch.long),
        "audio_embed_sizes": torch.tensor([2]),
        "audio_frames": torch.tensor([16]),
    }
    expanded_ids = [10, 248076, 248076, 11]
    processor = Mock(
        return_value={
            "input_ids": torch.tensor([expanded_ids]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            **features,
        }
    )
    processor.chat_template = "template"
    processor.apply_chat_template.return_value = "task<audio>"
    tokenizer = Mock()
    tokenizer.encode.return_value = [10, 99, 11]
    server = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(token_ids=[20, 21], log_probs=[-0.1, -0.2], extra_fields={}))
    )
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(
        data=SimpleNamespace(max_audio_dur=40, prompt_key="prompt", get=lambda key, default: default)
    )
    loop.rollout_config = SimpleNamespace(prompt_length=1024)
    loop.processor, loop.tokenizer, loop.server_manager = processor, tokenizer, server
    # runpy functions retain the module execution globals.
    namespace = loop.generate_row.__globals__
    namespace["load_audio"] = Mock(return_value=audio)
    namespace["sampling_params_for_row"] = Mock(return_value={"max_tokens": 512 if validate else 768})

    output = asyncio.run(loop.generate_row({"prompt": ["task"], "extra_info": {}}, {}, validate=validate))
    assert output.prompt_ids == expanded_ids
    assert output.response_ids == [20, 21]
    assert output.response_logprobs == [-0.1, -0.2]
    assert output.response_mask == [1, 1]
    request = server.generate.call_args.kwargs
    assert request["prompt_ids"] == [10, 99, 11]
    assert request["audio_data"][0] is audio

    worker = agent_loop["ASRWorker"]()
    # Repeated actor-input preparation must not tokenize or extract features.
    for _ in range(2):
        inputs = worker._compute_multi_modal_inputs(output, torch.tensor(expanded_ids + output.response_ids))
        assert inputs.keys() == features.keys()
        for key, value in features.items():
            assert inputs[key] is value
    processor.assert_called_once_with(text=["task<audio>"], audios=[audio], return_tensors="pt")
    namespace["load_audio"].assert_called_once_with({"prompt": ["task"], "extra_info": {}}, 40)
    tokenizer.decode.assert_not_called()
    assert "audios" not in output.multi_modal_data


@pytest.mark.parametrize("reference", ["", "are you running a business"])
def test_validation_keeps_empty_hypotheses_and_their_scores(agent_loop, reference):
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(data=SimpleNamespace(version=2609))
    output = SimpleNamespace(
        response_ids=[9],
        extra_fields={},
        metrics=SimpleNamespace(generate_sequences=1.0),
    )
    texts = ["<src=English><tgt=English>\n<verbatim></verbatim>"]
    loop.generate_segments = AsyncMock(return_value=([output], texts))
    loop.tokenizer = SimpleNamespace(eos_token_id=9, encode=Mock(return_value=[]))
    score = {"score": -1.0, "n_err": 5 if reference else 0, "n_ref": 5 if reference else 1}
    scorer = Mock(return_value=score)
    loop.run.__globals__["score_response"] = scorer
    rows = [{"data_source": "test", "reward_model": {"ground_truth": reference}, "extra_info": {}}]

    result = asyncio.run(loop.run({}, asr_validate=True, asr_segments=rows))

    loop.tokenizer.encode.assert_called_once_with("", add_special_tokens=False)
    assert scorer.call_args.args[2] is texts
    assert result.response_ids == [9]
    assert result.response_mask == [1]
    assert result.reward_score == score["score"]
    assert result.extra_fields["reward_extra_info"]["n_err"] == score["n_err"]
    assert result.extra_fields["reward_extra_info"]["n_ref"] == score["n_ref"]


def test_actor_inputs_without_multimodal_data(agent_loop):
    worker = agent_loop["ASRWorker"]()
    assert worker._compute_multi_modal_inputs(SimpleNamespace(multi_modal_data=None), torch.tensor([1])) is None


def test_hard_chunk_debug_compaction_preserves_raw_scoring(agent_loop):
    import json

    paths = [f"audio.zip!100:160044#{i * 2}:{(i + 1) * 2}" for i in range(3)]
    info = {"audio_path": paths, "n_segments": 3, "chunking_method": "hard_nonoverlapping"}
    parent_reference = "The exact full-parent reference."
    rows = [
        {
            "data_source": "test",
            "audio_path": path,
            "extra_info": info,
            "reward_model": {"ground_truth": parent_reference},
        }
        for path in paths
    ]
    texts = ["<verbatim>The exact</verbatim>", "<verbatim>full-parent</verbatim>", "<verbatim>reference.</verbatim>"]
    outputs = [
        SimpleNamespace(response_ids=[i], extra_fields={}, metrics=SimpleNamespace(generate_sequences=1.0))
        for i in range(3)
    ]
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(data=SimpleNamespace(version=2609))
    loop.generate_segments = AsyncMock(return_value=(outputs, texts))
    loop.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [30])
    scorer = Mock(return_value={"score": 1.0, "n_err": 0, "n_ref": 5})
    loop.run.__globals__["score_response"] = scorer

    parent = {**rows[0], "audio_path": paths}
    segments = [{"audio_path": path} for path in paths]
    result = asyncio.run(loop.run({}, asr_validate=True, asr_segments=segments, **parent))

    assert scorer.call_args.args[2] is texts
    assert scorer.call_args.args[1]["reward_model"]["ground_truth"] == parent_reference
    assert scorer.call_args.kwargs["extra_info"] == info
    assert result.reward_score == 1.0
    detail = json.loads(result.extra_fields["reward_extra_info"]["asr_detail"])
    assert "parent_row" not in detail and "parent_info" not in detail
    assert detail["extra_info"] == info
    assert detail["segment_outputs"] == texts
    assert [row["audio_path"] for row in detail["asr_segments"]] == paths


def test_grouped_validation_retains_first_segments_features(agent_loop):
    features = {"input_audio_embeds": torch.ones(1, 16, 80)}
    outputs = [
        SimpleNamespace(
            response_ids=[20 + index],
            response_logprobs=[-0.1],
            multi_modal_data={"multi_modal_inputs": features if index == 0 else {}},
            extra_fields={},
            metrics=SimpleNamespace(generate_sequences=1.0),
        )
        for index in range(2)
    ]
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(data=SimpleNamespace(version=2609))
    loop.generate_row = AsyncMock(side_effect=outputs)
    loop.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: str(ids[0]), encode=lambda text, **kwargs: [30, 31])
    namespace = loop.run.__globals__
    score = Mock(return_value={"score": 1.0})
    namespace["score_response"] = score
    rows = [{"data_source": "test", "extra_info": {"segment": index}} for index in range(2)]

    output = asyncio.run(loop.run({}, asr_validate=True, asr_segments=rows))
    assert loop.generate_row.await_count == 2
    assert score.call_args.args[2] == ["20", "21"]
    assert output.response_logprobs is None
    assert output.response_ids == [30, 31]
    inputs = agent_loop["ASRWorker"]()._compute_multi_modal_inputs(output, torch.tensor([30, 31]))
    assert inputs is features


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("segment_only", [False, True])
def test_both_modes_score_raw_headers_and_parent_reference(agent_loop, validate, segment_only):
    from recipe.phimm.agentic.scoring import score_response

    texts = ["<src=English><tgt=English>\n<verbatim>hello</verbatim>", ""]
    outputs = [
        SimpleNamespace(
            response_ids=[index],
            extra_fields={},
            metrics=SimpleNamespace(generate_sequences=1.0),
        )
        for index in range(2)
    ]
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = OmegaConf.create(
        {
            "data": {"version": 2609},
            "rewards": {
                "test": {
                    "path": "recipe.phimm.reward.asr_measure",
                    "name": "compute_score",
                    "reward_kwargs": {"measures": {"word": {}, "lang": {}, "fmt": {}}, "reduce": "mean"},
                }
            },
        }
    )
    loop.generate_segments = AsyncMock(return_value=(outputs, texts))
    encoded = []
    loop.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: encoded.append(text) or [30])
    loop.run.__globals__["score_response"] = score_response
    rows = [
        {"data_source": "test", "reward_model": {"ground_truth": "segment reference"}, "extra_info": {}} for _ in texts
    ]
    if segment_only:
        for index, row in enumerate(rows):
            row.update(audio_path=f"parent.wav#{index}:{index + 1}")
            row["extra_info"] = {"chunking_method": "hard_nonoverlapping", "audio_path": ["parent.wav"]}
    parent = {"ground_truth": "hello world"}
    shared = {"data_source": "test", "reward_model": parent, "extra_info": rows[0]["extra_info"]}
    transport = rows
    if segment_only:
        transport = [{"audio_path": row["audio_path"], "reward_model": row["reward_model"]} for row in rows]
    output = asyncio.run(loop.run({}, asr_validate=validate, asr_segments=transport, **shared))
    assert loop.generate_segments.call_args.args[0] == rows
    if not validate:
        assert len(output) == 2
        assert all(segment.reward_score == 0.5 for segment in output)
        output = output[0]
    result = output.extra_fields["reward_extra_info"]
    assert result["word"] == result["lang"] == result["fmt"] == 0.5
    assert output.reward_score == 0.5
    assert encoded == (["hello"] if validate else [])
    if validate:
        assert output.response_logprobs is None
        assert output.metrics.generate_sequences == 2


@pytest.fixture
def multi_turn_loop(agent_loop):
    class Tokenizer:
        specials = {"<audio>": 99, "<|im_start|>": 100, "<|im_end|>": 101}

        def encode(self, text, **kwargs):
            parts = re.split("(<audio>|<\\|im_start\\|>|<\\|im_end\\|>)", text)
            return [
                token
                for part in parts
                for token in ([self.specials[part]] if part in self.specials else [ord(char) + 256 for char in part])
            ]

        def decode(self, tokens, **kwargs):
            # Deliberately non-round-tripping: sampled IDs must never be replaced
            # by encoding this display/reward text.
            return f"transcript-{tokens[0]}"

    class Processor:
        chat_template = "chatml"

        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

        def __call__(self, *, text, audios, **kwargs):
            self.calls.append((text, audios))
            frames = audios[0][0]
            ids = Tokenizer().encode(text[0])
            expanded = [token for value in ids for token in ([248076] * (frames // 8) if value == 99 else [value])]
            return {
                "input_ids": torch.tensor([expanded]),
                "attention_mask": torch.ones(1, len(expanded), dtype=torch.long),
                "input_audio_embeds": torch.full((1, frames, 80), float(frames)),
                "audio_attention_mask": torch.ones(1, frames, dtype=torch.long),
                "audio_embed_sizes": torch.tensor([frames // 8]),
                "audio_frames": torch.tensor([frames]),
            }

    loop = agent_loop["ASRAgentLoop"]()
    loop.config = OmegaConf.create(
        {"data": {"prompt_key": "prompt", "max_audio_dur": 40, "max_model_length": 2048, "version": 2609}}
    )
    loop.rollout_config = OmegaConf.create(
        {
            "prompt_length": 128,
            "response_length": 1024,
            "custom": {
                "no_repeat_ngram_size": 0,
                "validation_no_repeat_ngram_size": 0,
                "validation_response_length": 512,
            },
        }
    )
    loop.processor, loop.tokenizer = Processor(), Tokenizer()
    loop.generate_segments.__globals__["load_audio"] = lambda row, duration: (row["frames"], 16000)
    rows = [
        {
            "prompt": [{"role": "user", "content": "task<audio>"}],
            "extra_info": {},
            "reward_model": {"ground_truth": f"reference-{i}"},
            "data_source": "test",
            "frames": frames,
        }
        for i, frames in enumerate((16, 8))
    ]
    generated = [[900, 901, 101], [902, 101]]

    async def generate(**kwargs):
        index = 0 if kwargs["audio_data"][0][0] == 16 else 1
        # Match the real server, which is allowed to consume sampling parameters.
        limit = kwargs["sampling_params"].pop("max_tokens")
        assert len(generated[index]) <= limit
        return SimpleNamespace(
            token_ids=generated[index],
            log_probs=[-float(token) / 1000 for token in generated[index]],
            extra_fields={"min_global_steps": index + 3, "max_global_steps": index + 4},
        )

    loop.server_manager = SimpleNamespace(generate=AsyncMock(side_effect=generate))
    return loop, rows, generated


def test_segments_have_independent_contexts_and_aligned_actor_inputs(multi_turn_loop):
    loop, rows, generated = multi_turn_loop
    outputs, texts = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))
    requests = sorted(
        (call.kwargs for call in loop.server_manager.generate.call_args_list),
        key=lambda request: request["audio_data"][0][0],
        reverse=True,
    )
    assert len(requests) == len(outputs) == 2
    for index, (request, output) in enumerate(zip(requests, outputs, strict=True)):
        assert request["audio_data"] == [(rows[index]["frames"], 16000)]
        expected_text = loop.processor.apply_chat_template(rows[index]["prompt"], add_generation_prompt=True)
        assert request["prompt_ids"] == loop.tokenizer.encode(expected_text)
        assert 900 not in request["prompt_ids"] and 902 not in request["prompt_ids"]
        assert output.response_ids == generated[index]
        assert output.response_mask == [1] * len(generated[index])
        assert output.response_logprobs == [-float(token) / 1000 for token in generated[index]]
        features = output.multi_modal_data["multi_modal_inputs"]
        assert features["audio_frames"].tolist() == [rows[index]["frames"]]
        assert features["input_audio_embeds"].shape == (1, rows[index]["frames"], 80)
        assert output.prompt_ids.count(248076) == rows[index]["frames"] // 8
    assert texts == ["transcript-900", "transcript-902"]
    assert len(loop.processor.calls) == 2


@pytest.mark.parametrize("validate", [False, True])
def test_max_audio_duration_is_checked_per_segment(multi_turn_loop, validate):
    import numpy as np

    from recipe.phimm.utils.audio import load_audio

    loop, rows, _ = multi_turn_loop
    loop.config.data.max_audio_dur = 1
    loop.generate_row.__globals__["load_audio"] = load_audio
    for row in rows:
        row.update(audio=np.zeros(12000, dtype=np.float32), sr=16000)
    loop.processor = Mock(
        side_effect=lambda **kwargs: {"input_ids": torch.tensor([[10]]), "attention_mask": torch.ones(1, 1)}
    )
    loop.processor.chat_template = "test"
    loop.processor.apply_chat_template.return_value = "task<audio>"
    loop.server_manager.generate = AsyncMock(
        return_value=SimpleNamespace(token_ids=[900], log_probs=None, extra_fields={})
    )

    outputs, _ = asyncio.run(loop.generate_segments(rows, {}, validate=validate))

    assert len(outputs) == 2  # Total 1.5s is allowed: each segment is 0.75s.
    assert [len(call.kwargs["audio_data"][0][0]) for call in loop.server_manager.generate.call_args_list] == [12000] * 2
    loop.processor.reset_mock()
    loop.server_manager.generate.reset_mock()
    rows[0]["audio"] = np.zeros(16001, dtype=np.float32)
    with pytest.raises(ValueError, match="exceeds max_audio_dur=1"):
        asyncio.run(loop.generate_row(rows[0], {}, validate=validate))
    loop.processor.assert_not_called()
    loop.server_manager.generate.assert_not_called()


@pytest.mark.parametrize("validate", [False, True])
def test_context_enters_user_prompt_and_scores_only_new_tokens(multi_turn_loop, validate):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": "generated"}}
    loop.rollout_config.prompt_length = 512
    outputs, texts = asyncio.run(loop.generate_segments(rows, {"logprobs": not validate}, validate=validate))
    requests = [call.kwargs for call in loop.server_manager.generate.call_args_list]
    for i, request in enumerate(requests):
        prefix = "" if i == 0 else "transcript-900"
        messages = [{**message} for message in rows[i]["prompt"]]
        if prefix:
            messages[-1]["content"] += f"\nPrevious context: {prefix}"
        text = loop.processor.apply_chat_template(messages, add_generation_prompt=True)
        assert text.endswith("<|im_start|>assistant\n")
        assert rows[i]["prompt"][-1]["content"] == "task<audio>"
        assert request["prompt_ids"] == loop.tokenizer.encode(text)
        assert loop.processor.calls[i][0] == [text]
        expected_actor_ids = [
            token
            for value in loop.tokenizer.encode(text)
            for token in ([248076] * (rows[i]["frames"] // 8) if value == 99 else [value])
        ]
        assert outputs[i].prompt_ids == expected_actor_ids
        assert outputs[i].multi_modal_data["multi_modal_inputs"]["audio_frames"].tolist() == [rows[i]["frames"]]
        assert outputs[i].response_ids == generated[i]
        assert outputs[i].response_mask == [1] * len(generated[i])
        assert outputs[i].response_logprobs == [-float(token) / 1000 for token in generated[i]]
        assert outputs[i].extra_fields["asr_previous_context"] == (f"Previous context: {prefix}" if prefix else "")
    assert texts == ["transcript-900", "transcript-902"]


def test_context_resets_between_parents_and_uses_only_previous_segment(multi_turn_loop):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": "generated"}}
    loop.rollout_config.prompt_length = 512

    async def evaluate():
        # Concurrent parents exercise the shared agent without sharing state.
        return await asyncio.gather(*(loop.generate_segments(rows + rows[:1], {}, validate=True) for _ in range(2)))

    results = asyncio.run(evaluate())
    for outputs, texts in results:
        assert [o.extra_fields["asr_previous_context"] for o in outputs] == [
            "",
            "Previous context: transcript-900",
            "Previous context: transcript-902",
        ]
        assert texts == ["transcript-900", "transcript-902", "transcript-900"]


@pytest.mark.parametrize(
    ("max_history", "filter_common", "expected"),
    [
        (1, True, ["", "*Qwen*, *Microsoft Research*, *OpenAI*", "*QWEN*"]),
        (1000, True, ["", "*Qwen*, *Microsoft Research*, *OpenAI*", "*QWEN*, *Microsoft Research*, *OpenAI*"]),
        (
            1,
            False,
            ["", "*Qwen*, *Microsoft Research*, *and*, *OpenAI*, *the*", "*know*, *you*, *QWEN*, *then*, *And*"],
        ),
    ],
)
def test_bias_context_reaches_rollout_and_actor(multi_turn_loop, max_history, filter_common, expected):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {
        "context_aware": {"enable": True, "mode": "bias", "max_history": max_history, "filter_common": filter_common}
    }
    loop.rollout_config.prompt_length = 512
    raw = {
        900: "<src=English><tgt=English>\n<VERBATIM>the OpenAI and Microsoft Research, uh, Q-wen, Qwen.</VERBATIM>",
        902: "<src=English><tgt=English>\n<VERBATIM>And then QWEN, you know.</VERBATIM>",
    }
    loop.tokenizer.decode = lambda ids, **kwargs: raw[ids[0]]
    for row in rows:
        row["prompt"][0]["content"] = "task<audio>\nThe language is English."

    outputs, texts = asyncio.run(loop.generate_segments(rows + rows[:1], {"logprobs": True}, validate=False))
    assert [out.extra_fields["asr_previous_context"] for out in outputs] == [
        f"Pay extra attention to the following phrases/words: {terms}." if terms else "" for terms in expected
    ]
    assert texts == [raw[900], raw[902], raw[900]]
    assert [out.response_ids for out in outputs] == generated + generated[:1]
    for out, row, call, terms in zip(
        outputs, rows + rows[:1], loop.server_manager.generate.call_args_list, expected, strict=True
    ):
        base = row["prompt"][0]["content"]
        assert base == "task<audio>\nThe language is English."
        content = base + (f"\nPay extra attention to the following phrases/words: {terms}." if terms else "")
        text = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
        request_ids = loop.tokenizer.encode(text)
        assert call.kwargs["prompt_ids"] == request_ids
        assert out.prompt_ids == [
            token for value in request_ids for token in ([248076] * (row["frames"] // 8) if value == 99 else [value])
        ]

    fresh, _ = asyncio.run(loop.generate_segments(rows[:1], {}, validate=True))
    assert fresh[0].extra_fields["asr_previous_context"] == ""


@pytest.mark.parametrize("max_history", [1, 1000])
@pytest.mark.parametrize(
    ("transcript", "filter_common"),
    [
        ("Well, uh, we have the.", True),
        ("...?!", False),
        ("2026, 3.14, 1,000, ½.", False),
        ("Erm, uh-huh, hmm.", False),
    ],
)
def test_bias_without_eligible_terms_keeps_base_prompt(multi_turn_loop, max_history, transcript, filter_common):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {"enable": True, "mode": "bias", "max_history": max_history, "filter_common": filter_common}
    }
    loop.rollout_config.prompt_length = 512
    loop.tokenizer.decode = lambda ids, **kwargs: f"<src=English><tgt=English>\n<VERBATIM>{transcript}</VERBATIM>"
    row = rows[1]
    base_text = loop.processor.apply_chat_template(row["prompt"], add_generation_prompt=True)
    base_rollout_ids = loop.tokenizer.encode(base_text)
    base_actor_ids = loop.processor(text=[base_text], audios=[(row["frames"], 16000)])["input_ids"][0].tolist()
    loop.processor.calls.clear()

    outputs, _ = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))

    assert outputs[1].extra_fields["asr_previous_context"] == ""
    assert loop.processor.calls[1][0] == [base_text]
    assert loop.server_manager.generate.call_args_list[1].kwargs["prompt_ids"] == base_rollout_ids
    assert outputs[1].prompt_ids == base_actor_ids


@pytest.mark.parametrize(
    ("filter_common", "filter_numbers", "expected"),
    [
        (True, True, "*GPT-4*, *3M*"),
        (True, False, "*GPT-4*, *3M*, *2026*, *314*, *1000*"),
        (False, True, "*GPT-4*, *3M*, *actually*, *usually*, *however*"),
        (False, False, "*GPT-4*, *3M*, *2026*, *314*, *1000*, *actually*, *usually*, *however*"),
    ],
)
def test_bias_filters_common_words_and_numbers_independently(multi_turn_loop, filter_common, filter_numbers, expected):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {
            "enable": True,
            "mode": "bias",
            "filter_common": filter_common,
            "filter_numbers": filter_numbers,
        }
    }
    loop.rollout_config.prompt_length = 512
    transcript = "however, usually, actually, 1,000, 3.14, 2026, 3M, GPT4, GPT-4."
    loop.tokenizer.decode = lambda ids, **kwargs: f"<src=English><tgt=English>\n<VERBATIM>{transcript}</VERBATIM>"

    outputs, _ = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))

    assert (
        outputs[1].extra_fields["asr_previous_context"]
        == f"Pay extra attention to the following phrases/words: {expected}."
    )


@pytest.mark.parametrize("max_history", [1, 1000])
def test_bias_preserves_vanity_phone_spelling(multi_turn_loop, max_history):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {"enable": True, "mode": "bias", "max_history": max_history, "filter_numbers": True}
    }
    loop.rollout_config.prompt_length = 512
    loop.tokenizer.decode = lambda ids, **kwargs: "1800flowers, 1-800-FLOWERS, 425-555-0123."

    outputs, _ = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))

    assert (
        outputs[1].extra_fields["asr_previous_context"]
        == "Pay extra attention to the following phrases/words: *1-800-FLOWERS*."
    )
    assert "Pay extra attention to the following phrases/words: *1-800-FLOWERS*." in loop.processor.calls[1][0][0]


@pytest.mark.parametrize(
    ("mode", "expected"), [("bias", "*Qwen*, *uh-huh*, *erm*, *UH*"), ("text", "UH, erm, uh-huh, Qwen.")]
)
def test_filler_filter_can_be_disabled_and_does_not_change_previous_text(multi_turn_loop, mode, expected):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "mode": mode, "filter_fillers": mode == "text"}}
    loop.rollout_config.prompt_length = 512
    transcript = "UH, erm, uh-huh, Qwen."
    loop.tokenizer.decode = lambda ids, **kwargs: f"<src=English><tgt=English>\n<VERBATIM>{transcript}</VERBATIM>"
    outputs, _ = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))
    assert outputs[1].extra_fields["asr_previous_context"] == (
        f"Previous context: {expected}"
        if mode == "text"
        else f"Pay extra attention to the following phrases/words: {expected}."
    )


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("mode", ["text", "bias"])
def test_response_window_reaches_prompts_and_resets_per_trajectory(multi_turn_loop, validate, mode):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {"enable": True, "mode": mode, "max_history": 2, "validation_source": "generated"}
    }
    loop.rollout_config.prompt_length = 512
    transcripts = iter(["Alpha.", "Beta.", "Gamma.", "Delta."])
    loop.tokenizer.decode = lambda ids, **kwargs: next(transcripts)
    outputs, _ = asyncio.run(loop.generate_segments(rows * 2, {"logprobs": True}, validate=validate))
    expected = (
        ["", "Alpha.", "Alpha.\nBeta.", "Beta.\nGamma."]
        if mode == "text"
        else ["", "*Alpha*", "*Beta*, *Alpha*", "*Gamma*, *Beta*"]
    )
    assert [output.extra_fields["asr_previous_context"] for output in outputs] == [
        (
            f"Previous context: {value}"
            if mode == "text"
            else f"Pay extra attention to the following phrases/words: {value}."
        )
        if value
        else ""
        for value in expected
    ]
    for index, context in enumerate(expected[1:], start=1):
        assert context in loop.processor.calls[index][0][0]
    loop.tokenizer.decode = lambda ids, **kwargs: "Fresh."
    fresh, _ = asyncio.run(loop.generate_segments(rows[:1], {}, validate=validate))
    assert fresh[0].extra_fields["asr_previous_context"] == ""


@pytest.mark.parametrize(("max_history", "after_third"), [(1, "*NVIDIA*"), (1000, "*NVIDIA*, *Q-wen*")])
def test_bias_keeps_most_recent_distinct_terms(max_history, after_third):
    from recipe.phimm.agentic.context_prompt import ContextPrompt

    context = ContextPrompt("bias", max_history=max_history, max_terms=2, extra_common_words=["routine"])
    context.observe("THE and we, uh, don't. Routine.")
    assert context.context == ""
    context.observe("OpenAI, Qwen.")
    assert context.context == "*Qwen*, *OpenAI*"
    context.observe("OpenAI, Microsoft Research and QWEN, Q-wen.")
    assert context.context == "*Q-wen*, *Microsoft Research*"
    context.observe("NVIDIA.")
    assert context.context == after_third


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize(
    ("raw_response", "transcript"),
    [
        ("<src=English><tgt=English>\n<VERBATIM>\nHello there.</VERBATIM>", "Hello there."),
        (
            "<src=English><tgt=English>\n<TXT><READABLE>Hello.</READABLE></TXT>\n"
            "<src=French><tgt=French>\n<LEXICAL>Bonjour.</LEXICAL>",
            "Hello. Bonjour.",
        ),
        ("<src=English><tgt=English>\n<VERBATIM><foreign_language>bonjour</foreign_language>", "bonjour"),
        ("<nonspeech>", ""),
        ("<src=English><tgt=English>\n<VERBATIM></VERBATIM>", ""),
    ],
)
def test_context_contains_only_transcript_and_preserves_raw_scoring(
    multi_turn_loop, validate, raw_response, transcript
):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": "generated"}}
    loop.rollout_config.prompt_length = 512
    loop.tokenizer.decode = lambda ids, **kwargs: raw_response if ids[0] == 900 else "current transcript"
    outputs, texts = asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=validate))

    assert texts == [raw_response, "current transcript"]
    assert outputs[0].response_ids == generated[0]
    assert outputs[1].extra_fields["asr_previous_context"] == (f"Previous context: {transcript}" if transcript else "")
    expected_user = "task<audio>" + (f"\nPrevious context: {transcript}" if transcript else "")
    expected = loop.processor.apply_chat_template(
        [{"role": "user", "content": expected_user}], add_generation_prompt=True
    )
    assert loop.processor.calls[1][0] == [expected]
    assert rows[1]["prompt"] == [{"role": "user", "content": "task<audio>"}]


@pytest.mark.parametrize("validate", [False, True])
def test_prefix_reaches_model(multi_turn_loop, validate):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {
            "enable": True,
            "mode": "text",
            "validation_source": "generated",
            "prefix": "Previous segment transcript (for context):",
        }
    }
    loop.rollout_config.prompt_length = 512
    loop.tokenizer.decode = lambda ids, **kwargs: "Alpha." if ids[0] == 900 else "Beta."
    outputs, _ = asyncio.run(loop.generate_segments(rows, {}, validate=validate))
    assert "Previous segment transcript" not in loop.processor.calls[0][0][0]
    assert "Previous segment transcript (for context): Alpha." in loop.processor.calls[1][0][0]
    assert outputs[1].extra_fields["asr_previous_context"] == "Previous segment transcript (for context): Alpha."


def test_context_counts_towards_prompt_limit(multi_turn_loop):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": "generated"}}
    text = loop.processor.apply_chat_template(rows[0]["prompt"], add_generation_prompt=True)
    loop.rollout_config.prompt_length = len(loop.tokenizer.encode(text)) + rows[0]["frames"] // 8 - 1
    with pytest.raises(ValueError, match="Audio prompt has"):
        asyncio.run(loop.generate_segments(rows, {}, validate=True))
    assert loop.server_manager.generate.await_count == 1


@pytest.mark.parametrize("context_enabled", [False, True])
def test_training_scores_combined_responses_once_and_shares_reward(multi_turn_loop, context_enabled):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": context_enabled}}
    loop.rollout_config.prompt_length = 512
    score = Mock(return_value={"score": 0.5})
    loop.run.__globals__["score_response"] = score
    reference = {"ground_truth": "reference-0\nreference-1"}
    baseline = {"greedy_reward": {"score": 0}}
    outputs = asyncio.run(
        loop.run({"logprobs": True}, asr_validate=False, asr_segments=rows, reward_model=reference, extra_info=baseline)
    )
    score.assert_called_once()
    assert score.call_args.args[1]["reward_model"] == reference
    assert score.call_args.args[2] == ["transcript-900", "transcript-902"]
    assert score.call_args.kwargs["extra_info"] == baseline
    assert len(outputs) == 2
    for index, output in enumerate(outputs):
        assert output.reward_score == 0.5
        assert output.response_ids == generated[index]
        assert output.extra_fields["asr_segment_index"] == index
        assert output.extra_fields["asr_num_segments"] == 2
        assert output.extra_fields["reward_extra_info"]["score"] == 0.5


@pytest.mark.parametrize("context_enabled", [False, True])
def test_greedy_baseline_uses_its_own_segment_context(multi_turn_loop, context_enabled):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": context_enabled}}
    loop.rollout_config.prompt_length = 512
    sample = {**rows[0], "asr_segments": rows, "reward_model": {"ground_truth": "combined reference"}}
    score = Mock(return_value={"score": 0, "word": 0.8})
    loop.run.__globals__["score_response"] = score
    text, result = asyncio.run(loop.greedy_baseline(sample))
    assert loop.server_manager.generate.await_count == 2
    for call in loop.server_manager.generate.call_args_list:
        assert call.kwargs["sampling_params"]["temperature"] == 0
        assert call.kwargs["sampling_params"]["logprobs"] is False
        assert len(call.kwargs["audio_data"]) == 1
    assert loop.processor.calls[0][0][0].endswith("<|im_start|>assistant\n")
    second_text = loop.processor.calls[1][0][0]
    assert second_text.endswith("<|im_start|>assistant\n")
    assert ("Previous context: transcript-900<|im_end|>" in second_text) is context_enabled
    score.assert_called_once()
    assert score.call_args.args[1]["reward_model"]["ground_truth"] == "combined reference"
    assert score.call_args.args[2] == ["transcript-900", "transcript-902"]
    assert text == "transcript-900\ntranscript-902"
    assert result["word"] == 0.8


@pytest.mark.parametrize("trajectory", ["sampled", "greedy", "validation"])
@pytest.mark.parametrize("context_enabled", [False, True])
def test_training_and_validation_default_context_sources(multi_turn_loop, trajectory, context_enabled):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": context_enabled}}
    loop.rollout_config.prompt_length = 512
    uses_context = context_enabled and trajectory != "validation"
    if trajectory == "greedy":
        loop.run.__globals__["score_response"] = Mock(return_value={"score": 0.5})
        asyncio.run(loop.greedy_baseline({**rows[0], "asr_segments": rows}))
    else:
        validate = trajectory == "validation"
        outputs, _ = asyncio.run(loop.generate_segments(rows, {"logprobs": not validate}, validate=validate))
        assert [o.extra_fields["asr_previous_context"] for o in outputs] == [
            "",
            "Previous context: transcript-900" if uses_context else "",
        ]
    expected_prefix = "transcript-900" if uses_context else ""
    second_text = next(text[0][0] for text in loop.processor.calls if text[1][0][0] == rows[1]["frames"])
    assert second_text.endswith("<|im_start|>assistant\n")
    assert (f"Previous context: {expected_prefix}<|im_end|>" in second_text) is uses_context


def test_sampled_and_greedy_contexts_are_isolated(multi_turn_loop):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": True}
    loop.rollout_config.prompt_length = 512
    loop.run.__globals__["score_response"] = Mock(return_value={"score": 0.5})

    async def generate(**kwargs):
        sampled = kwargs["sampling_params"]["logprobs"]
        first = kwargs["audio_data"][0][0] == 16
        token = (910 if sampled else 920) + (0 if first else 1)
        return SimpleNamespace(token_ids=[token], log_probs=[-0.1] if sampled else None, extra_fields={})

    loop.server_manager.generate.side_effect = generate
    sample = {**rows[0], "asr_segments": rows}

    async def trajectories():
        return await asyncio.gather(
            loop.generate_segments(rows, {"logprobs": True}, validate=False), loop.greedy_baseline(sample)
        )

    (outputs, texts), (greedy, _) = asyncio.run(trajectories())
    assert texts == ["transcript-910", "transcript-911"]
    assert greedy == "transcript-920\ntranscript-921"
    assert [o.extra_fields["asr_previous_context"] for o in outputs] == ["", "Previous context: transcript-910"]
    for call in loop.server_manager.generate.call_args_list:
        request = call.kwargs
        if request["audio_data"][0][0] == 8:
            prefix = "transcript-910" if request["sampling_params"]["logprobs"] else "transcript-920"
            messages = [{**message} for message in rows[1]["prompt"]]
            messages[-1]["content"] += f"\nPrevious context: {prefix}"
            text = loop.processor.apply_chat_template(messages, add_generation_prompt=True)
            assert request["prompt_ids"] == loop.tokenizer.encode(text)
    assert all(o.response_mask == [1] and o.response_logprobs == [-0.1] for o in outputs)


def test_segments_reject_missing_sampled_logprobs(multi_turn_loop):
    loop, rows, _ = multi_turn_loop
    loop.server_manager.generate = AsyncMock(return_value=SimpleNamespace(token_ids=[900], log_probs=None))
    with pytest.raises(ValueError, match="one rollout logprob"):
        asyncio.run(loop.generate_segments(rows, {"logprobs": True}, validate=False))


def test_segments_reject_empty_samples(multi_turn_loop):
    loop, _, _ = multi_turn_loop
    with pytest.raises(ValueError, match="at least one segment"):
        asyncio.run(loop.generate_segments([], {}, validate=False))
    loop.server_manager.generate.assert_not_called()


@pytest.mark.parametrize("trajectory", ["sampled", "greedy"])
def test_reference_training_context_submits_all_segments_before_any_completes(multi_turn_loop, trajectory):
    loop, rows, generated = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "training_source": "reference", "max_history": 1}}
    loop.rollout_config.prompt_length = 512
    rows[0]["asr_reference_text"] = "Annotated previous segment."
    rows[1]["asr_reference_text"] = "Future reference."
    original_generate = loop.server_manager.generate.side_effect
    requests = []

    async def run():
        started = asyncio.Event()

        async def generate(**request):
            requests.append(request)
            if len(requests) == len(rows):
                started.set()
            # A sequential implementation times out here: no response can
            # finish until every segment has reached the inference server.
            await asyncio.wait_for(started.wait(), timeout=5)
            return await original_generate(**request)

        loop.server_manager.generate.side_effect = generate
        if trajectory == "greedy":
            loop.run.__globals__["score_response"] = Mock(return_value={"score": 0.5})
            text, result = await loop.greedy_baseline({**rows[0], "asr_segments": rows})
            assert text == "transcript-900\ntranscript-902" and result["score"] == 0.5
        else:
            outputs, texts = await loop.generate_segments(rows, {"logprobs": True}, validate=False)
            assert [o.response_ids for o in outputs] == generated
            assert texts == ["transcript-900", "transcript-902"]
            assert [o.extra_fields["asr_previous_context"] for o in outputs] == [
                "",
                "Previous context: Annotated previous segment.",
            ]

    asyncio.run(run())
    second_text = next(text[0][0] for text in loop.processor.calls if text[1][0][0] == 8)
    assert "Previous context: Annotated previous segment." in second_text
    assert "transcript-900" not in second_text and "reference-1" not in second_text
    assert rows[1]["prompt"][-1]["content"] == "task<audio>"


def test_reference_training_context_never_enters_validation(multi_turn_loop):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "training_source": "reference"}}
    loop.rollout_config.prompt_length = 512
    for row in rows:
        row["asr_reference_text"] = "SECRET VALIDATION LABEL"
    outputs, _ = asyncio.run(loop.generate_segments(rows, {}, validate=True))
    assert [o.extra_fields["asr_previous_context"] for o in outputs] == ["", ""]
    assert all("SECRET" not in text[0][0] for text in loop.processor.calls)


@pytest.mark.parametrize("trajectory", ["sampled", "greedy", "validation"])
def test_own_reference_text_builds_previous_only_prompts(multi_turn_loop, trajectory):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {
        "context_aware": {
            "enable": True,
            "training_source": "reference",
            "validation_source": "reference",
            "max_history": 4,
        }
    }
    loop.rollout_config.prompt_length = 512
    rows[0]["asr_reference_text"] = "First reference."
    rows[1]["asr_reference_text"] = "Future reference must never enter its own prompt."
    outputs, _ = asyncio.run(
        loop.generate_segments(rows, {}, validate=trajectory != "sampled", training_context=trajectory != "validation")
    )
    assert [output.extra_fields["asr_previous_context"] for output in outputs] == [
        "",
        "Previous context: First reference.",
    ]
    assert all("Future reference" not in text[0][0] for text in loop.processor.calls)


@pytest.mark.parametrize("window,expected", [(1, ""), (2, "Previous context: First reference.")])
def test_own_reference_text_history_keeps_empty_turns(multi_turn_loop, window, expected):
    loop, rows, _ = multi_turn_loop
    rows = [dict(rows[0], asr_reference_text=text) for text in ["First reference.", "", "Current."]]
    prompts = loop._reference_prompts({"max_history": window}, rows)
    assert prompts == ["", "Previous context: First reference.", expected]


@pytest.mark.parametrize("trajectory", ["sampled", "greedy"])
def test_original_single_clip_needs_no_reference_history(multi_turn_loop, trajectory):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "training_source": "reference"}}
    row = dict(rows[0])
    row.pop("asr_reference_text", None)
    outputs, _ = asyncio.run(loop.generate_segments([row], {}, validate=trajectory == "greedy", training_context=True))
    assert len(outputs) == 1
    assert outputs[0].extra_fields["asr_previous_context"] == ""


@pytest.mark.parametrize("invalid", [None, 1, ["text"]])
def test_own_reference_text_rejects_malformed_segments_before_decode(multi_turn_loop, invalid):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "training_source": "reference"}}
    rows[0]["asr_reference_text"] = "First reference."
    rows[1]["asr_reference_text"] = invalid
    with pytest.raises(ValueError, match="segment_reference_texts"):
        asyncio.run(loop.generate_segments(rows, {}, validate=False))
    loop.server_manager.generate.assert_not_called()


@pytest.mark.parametrize("reference", [None, ["label"], [None], 1])
@pytest.mark.parametrize("validate", [False, True])
def test_reference_context_rejects_missing_or_malformed_data_before_generation(multi_turn_loop, reference, validate):
    loop, rows, _ = multi_turn_loop
    source_key = "validation_source" if validate else "training_source"
    loop.config.asr = {"context_aware": {"enable": True, source_key: "reference"}}
    rows[0]["asr_reference_text"] = "First label."
    rows[1]["asr_reference_text"] = reference
    with pytest.raises(ValueError, match="offline_reference_context"):
        asyncio.run(loop.generate_segments(rows, {}, validate=validate))
    loop.server_manager.generate.assert_not_called()


@pytest.mark.parametrize("trajectory", ["sampled", "greedy", "validation"])
@pytest.mark.parametrize(
    "step,training_prompt",
    [
        (1, ""),
        (200, ""),
        (201, "Annotated text."),
        (400, "Annotated text."),
        (401, "transcript-900"),
        (600, "transcript-900"),
        (601, "transcript-900"),
    ],
)
def test_context_schedule_boundaries_reach_sampled_greedy_and_validation(
    multi_turn_loop, trajectory, step, training_prompt
):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = OmegaConf.create(
        {
            "context_aware": {
                "enable": True,
                "training_source": [
                    {"start_step": 1, "source": None},
                    {"start_step": 201, "source": "reference"},
                    {"start_step": 401, "source": "generated"},
                ],
            }
        }
    )
    loop.rollout_config.prompt_length = 512
    # Context-off and generated phases must not require annotated data.
    if training_prompt == "Annotated text.":
        rows[0]["asr_reference_text"] = training_prompt
        rows[1]["asr_reference_text"] = "Current label."
    loop.run.__globals__["score_response"] = Mock(return_value={"score": 0.5})
    if trajectory == "greedy":
        asyncio.run(loop.greedy_baseline({**rows[0], "asr_segments": rows, "global_steps": step}))
    else:
        asyncio.run(
            loop.run(
                {"logprobs": trajectory == "sampled"},
                asr_validate=trajectory == "validation",
                asr_segments=rows,
                extra_info={},
                global_steps=step,
            )
        )
    expected = "" if trajectory == "validation" else training_prompt
    second_text = next(text[0][0] for text in loop.processor.calls if text[1][0][0] == 8)
    assert ("Previous context:" in second_text) is bool(expected)
    if expected:
        assert f"Previous context: {expected}<|im_end|>" in second_text
    assert loop.config.asr.context_aware.enable is True


@pytest.mark.parametrize("trajectory", ["sampled", "greedy", "validation"])
@pytest.mark.parametrize(
    "step,validation_prompt",
    [(0, ""), (1, ""), (200, ""), (201, "Annotated text."), (400, "Annotated text."), (401, "transcript-900")],
)
def test_validation_schedule_is_independent_of_training(multi_turn_loop, trajectory, step, validation_prompt):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = OmegaConf.create(
        {
            "context_aware": {
                "enable": True,
                "training_source": "generated",
                "validation_source": [
                    {"start_step": 1, "source": None},
                    {"start_step": 201, "source": "reference"},
                    {"start_step": 401, "source": "generated"},
                ],
            }
        }
    )
    loop.rollout_config.prompt_length = 512
    if validation_prompt == "Annotated text.":
        rows[0]["asr_reference_text"] = validation_prompt
        rows[1]["asr_reference_text"] = "Current label."
    loop.run.__globals__["score_response"] = Mock(return_value={"score": 0.5})
    if trajectory == "greedy":
        asyncio.run(loop.greedy_baseline({**rows[0], "asr_segments": rows, "global_steps": step}))
    else:
        asyncio.run(
            loop.run(
                {"logprobs": trajectory == "sampled"},
                asr_validate=trajectory == "validation",
                asr_segments=rows,
                extra_info={},
                global_steps=step,
            )
        )
    expected = validation_prompt if trajectory == "validation" else "transcript-900"
    second_text = next(text[0][0] for text in loop.processor.calls if text[1][0][0] == 8)
    assert ("Previous context:" in second_text) is bool(expected)
    if expected:
        assert f"Previous context: {expected}<|im_end|>" in second_text


@pytest.mark.parametrize(
    "source,expected", [(None, ""), ("reference", "Annotated text."), ("generated", "transcript-900")]
)
def test_validation_fixed_sources_reach_prompt(multi_turn_loop, source, expected):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": source}}
    loop.rollout_config.prompt_length = 512
    if source == "reference":
        rows[0]["asr_reference_text"] = expected
        rows[1]["asr_reference_text"] = "Current label."
    outputs, _ = asyncio.run(loop.generate_segments(rows, {}, validate=True))
    assert [o.extra_fields["asr_previous_context"] for o in outputs] == [
        "",
        f"Previous context: {expected}" if expected else "",
    ]


@pytest.mark.parametrize("source", [None, "None", "none"])
def test_no_context_source_submits_segments_in_parallel(multi_turn_loop, source):
    loop, rows, _ = multi_turn_loop
    loop.config.asr = {"context_aware": {"enable": True, "training_source": source}}
    loop.rollout_config.prompt_length = 512
    original_generate = loop.server_manager.generate.side_effect

    async def run():
        started = asyncio.Event()
        requests = []

        async def generate(**request):
            requests.append(request)
            if len(requests) == len(rows):
                started.set()
            await asyncio.wait_for(started.wait(), timeout=5)
            return await original_generate(**request)

        loop.server_manager.generate.side_effect = generate
        outputs, _ = await loop.generate_segments(rows, {"logprobs": True}, validate=False)
        assert [o.extra_fields["asr_previous_context"] for o in outputs] == ["", ""]

    asyncio.run(run())


@pytest.mark.parametrize("trajectory", ["sampled", "greedy", "validation"])
@pytest.mark.parametrize("mode", ["text", "bias"])
@pytest.mark.parametrize("chain_size", [-1, 1, 2, 3, 10])
def test_generated_context_parallel_chains_preserve_order_and_isolate_history(agent_loop, trajectory, mode, chain_size):
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = OmegaConf.create(
        {
            "asr": {
                "context_aware": {
                    "enable": True,
                    "mode": mode,
                    "max_history": 2,
                    "training_source": "generated",
                    "validation_source": "generated",
                    "chain_size": chain_size,
                }
            }
        }
    )
    names = ["NVIDIA", "OpenAI", "Cytiva", "Pall", "Danaher"]
    loop.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: names[ids[0]])
    rows = [{"index": i} for i in range(len(names))]
    size = len(rows) if chain_size == -1 else chain_size
    heads = set(range(0, len(rows), size))
    contexts, finished = {}, []

    async def run():
        all_heads_started, other_chains_finished = asyncio.Event(), asyncio.Event()
        started = set()

        async def generate(row, sampling_params, *, validate, previous_context):
            i = row["index"]
            assert validate == (trajectory != "sampled")
            # Every prior segment in this chain must have completed first.
            assert all(j in finished for j in range((i // size) * size, i))
            contexts[i] = previous_context
            started.add(i)
            if heads <= started:
                all_heads_started.set()
            await all_heads_started.wait()  # A serial implementation deadlocks here when size < len(rows).
            if len(heads) > 1 and i == 0:
                await other_chains_finished.wait()  # Force completion out of input order.
            finished.append(i)
            if all(j in finished for j in range(size, len(rows))):
                other_chains_finished.set()
            return SimpleNamespace(response_ids=[i], extra_fields={"asr_previous_context": previous_context})

        loop.generate_row = generate
        return await asyncio.wait_for(
            loop.generate_segments(
                rows, {}, validate=trajectory != "sampled", training_context=trajectory != "validation"
            ),
            timeout=5,
        )

    outputs, texts = asyncio.run(run())
    assert texts == names
    assert [o.response_ids for o in outputs] == [[i] for i in range(len(rows))]
    for i, output in enumerate(outputs):
        history = names[max((i // size) * size, i - 2) : i]
        if not history:
            expected = ""
        elif mode == "text":
            expected = "Previous context: " + "\n".join(history)
        else:
            terms = ", ".join(f"*{name}*" for name in reversed(history))
            expected = f"Pay extra attention to the following phrases/words: {terms}."
        assert contexts[i] == output.extra_fields["asr_previous_context"] == expected
    if len(heads) > 1:
        assert finished[0] != 0


@pytest.mark.parametrize("chain_size", [0, -2, True, False, 1.5, "2", None])
def test_generated_context_rejects_invalid_chain_size(agent_loop, chain_size):
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(asr={"context_aware": {"enable": True, "chain_size": chain_size}})
    loop.generate_row = AsyncMock()
    with pytest.raises(ValueError, match="chain_size must be -1 or a positive integer"):
        asyncio.run(loop.generate_segments([{}], {}, validate=False))
    loop.generate_row.assert_not_called()


def test_generated_chain_failure_cancels_other_chains(agent_loop):
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = SimpleNamespace(asr={"context_aware": {"enable": True, "chain_size": 2}})
    cancelled, started = [], []

    async def run():
        second_chain_started = asyncio.Event()

        async def generate(row, *args, **kwargs):
            started.append(row)
            if row == 0:
                await second_chain_started.wait()
                raise RuntimeError("decode failed")
            second_chain_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(row)
                raise

        loop.generate_row = generate
        with pytest.raises(RuntimeError, match="decode failed"):
            await asyncio.wait_for(loop.generate_segments(list(range(4)), {}, validate=False), timeout=5)

    asyncio.run(run())
    assert started == [0, 2]
    assert cancelled == [2]


def test_u2_validation_decodes_with_history_and_scores_full_reference_once(agent_loop):
    import json

    from recipe.phimm.agentic.scoring import score_response

    loop = agent_loop["ASRAgentLoop"]()
    loop.config = OmegaConf.create(
        {
            "asr": {"context_aware": {"enable": True, "validation_source": "generated"}},
            "data": {"version": 2609},
            "rewards": {
                "test": {
                    "path": "recipe.phimm.reward.asr_eval",
                    "name": "openasr_en_eval",
                    "reward_kwargs": {"version": 2609},
                }
            },
        }
    )
    outputs = [
        SimpleNamespace(response_ids=[i], extra_fields={}, metrics=SimpleNamespace(generate_sequences=1.0))
        for i in range(2)
    ]
    calls = []

    async def generate(row, params, *, validate, previous_context=""):
        calls.append(previous_context)
        output = outputs[len(calls) - 1]
        output.extra_fields["asr_previous_context"] = previous_context
        return output

    loop.generate_row = generate
    loop.tokenizer = SimpleNamespace(
        decode=lambda ids, **kwargs: ["hello", "world"][ids[0]], encode=lambda text, **kwargs: [30]
    )
    loop.run.__globals__["score_response"] = score_response
    rows = [
        {"data_source": "test", "reward_model": {"ground_truth": "hello world"}, "extra_info": {}} for _ in range(2)
    ]
    output = asyncio.run(loop.run({}, asr_validate=True, asr_segments=rows))
    assert calls == ["", "Previous context: hello"]
    info = output.extra_fields["reward_extra_info"]
    assert info["n_err"] == 0 and info["n_ref"] == 2
    detail = json.loads(info["asr_detail"])
    assert detail["previous_contexts"] == ["", "Previous context: hello"]
    assert detail["segment_outputs"] == ["hello", "world"]


@pytest.mark.parametrize("validate", [False, True])
def test_random_merge_audio_list_enters_context_decode_in_order(multi_turn_loop, validate):
    import datasets

    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.data.dataset import augment
    from recipe.phimm.tools.random_merge_list import random_merge

    loop, _, _ = multi_turn_loop
    raw = datasets.Dataset.from_list(
        [
            {"audio_path": path, "text": text, "prompt": "task<audio>", "audio_length": 1.0}
            for path, text in [("a.wav", "reference a"), ("b.wav", "reference b")]
        ]
    )
    prepared = augment(
        random_merge(raw, max_audio_length=3),
        post_process={"verl_format": {"prompt_key": "prompt"}},
    )
    dataset = ASRDataset.__new__(ASRDataset)
    dataset.ds, dataset.groups, dataset.prompt_key = prepared, None, "prompt"
    sample = dataset[0]
    loop.config.asr = {"context_aware": {"enable": True, "validation_source": "generated"}}
    loop.rollout_config.prompt_length = 512
    frames = {"a.wav": 16, "b.wav": 8}
    loop.generate_segments.__globals__["load_audio"] = lambda row, duration: (frames[row["audio_path"]], 16000)
    from recipe.phimm.agentic.details import RUNTIME_FIELDS

    shared = {key: value for key, value in sample.items() if key not in RUNTIME_FIELDS}
    rows = [
        {**shared, **s, "extra_info": {**shared["extra_info"], **s.get("extra_info", {})}}
        for s in sample["asr_segments"]
    ]
    outputs, texts = asyncio.run(loop.generate_segments(rows, {}, validate=validate))
    assert len(outputs) == 2
    assert [out.extra_fields["asr_previous_context"] for out in outputs] == ["", f"Previous context: {texts[0]}"]
    requests = [call.kwargs for call in loop.server_manager.generate.call_args_list]
    assert [request["audio_data"][0][0] for request in requests] == [frames[path] for path in sample["audio_path"]]
    messages = [{**message} for message in sample["prompt"]]
    messages[-1]["content"] += f"\nPrevious context: {texts[0]}"
    assert requests[1]["prompt_ids"] == loop.tokenizer.encode(
        loop.processor.apply_chat_template(messages, add_generation_prompt=True)
    )
    assert sample["reward_model"]["ground_truth"] == " ".join(
        "reference a" if path == "a.wav" else "reference b" for path in sample["audio_path"]
    )


def _distill_loop(agent_loop, *, teacher_forced):
    audio = (object(), 16000)
    expanded_ids = [10, 248076, 248076, 248076, 11]
    processor = Mock(return_value={"input_ids": torch.tensor([expanded_ids]), "feat": torch.ones(1, 2)})
    processor.chat_template = "template"
    processor.apply_chat_template.side_effect = lambda messages, add_generation_prompt, **kwargs: (
        "task<audio>" if add_generation_prompt else "task<audio>" + messages[-1]["content"] + "<|im_end|>\n"
    )
    tokenizer = Mock()
    tokenizer.eos_token_id = 101
    tokenizer.encode.side_effect = lambda text, **kwargs: ([10, 99, 11] if text == "task<audio>" else [40, 41, 101, 7])
    tokenizer.decode.return_value = "hyp"
    server = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(token_ids=[20, 21], log_probs=[-0.1, -0.2], extra_fields={}))
    )
    loop = agent_loop["ASRAgentLoop"]()
    loop.config = OmegaConf.create(
        {
            "data": {"max_audio_dur": None, "prompt_key": "prompt", "version": 2609},
            "asr": {"teacher_forced": teacher_forced},
            "distillation": {"enabled": True},
        }
    )
    loop.rollout_config = SimpleNamespace(prompt_length=1024)
    loop.processor, loop.tokenizer, loop.server_manager = processor, tokenizer, server
    namespace = loop.generate_row.__globals__
    namespace["load_audio"] = Mock(return_value=audio)
    namespace["sampling_params_for_row"] = Mock(return_value={"max_tokens": 768})
    namespace["score_response"] = Mock(return_value={"score": -0.1, "n_err": 1, "n_ref": 10})
    row = {"data_source": "earnings_org", "prompt": ["task"], "extra_info": {}}
    return loop, row, audio, expanded_ids


def test_teacher_forced_training_uses_target_without_generation(agent_loop):
    loop, row, audio, expanded_ids = _distill_loop(agent_loop, teacher_forced=True)
    kwargs = {**row, "reward_model": {"gt_output": "pseudo"}, "asr_segments": [{}]}
    output = asyncio.run(loop.run({}, asr_validate=False, **kwargs))
    loop.server_manager.generate.assert_not_called()
    assert output.prompt_ids == expanded_ids
    assert output.response_ids == [40, 41, 101]  # stops after <|im_end|>
    assert output.response_mask == [1, 1, 1]
    assert output.response_logprobs is None
    assert output.multi_modal_data["audios"][0] is audio
    assert output.extra_fields["asr_inference_prompt_ids"] == [10, 99, 11]
    assert output.reward_score == -0.1


def test_teacher_forced_validation_still_generates(agent_loop):
    loop, row, _, _ = _distill_loop(agent_loop, teacher_forced=True)
    kwargs = {**row, "reward_model": {"gt_output": "pseudo"}, "asr_segments": [{}]}
    output = asyncio.run(loop.run({}, asr_validate=True, **kwargs))
    loop.server_manager.generate.assert_called_once()
    assert "audios" not in output.multi_modal_data
    assert "asr_inference_prompt_ids" not in output.extra_fields


def test_on_policy_rollout_keeps_teacher_inputs(agent_loop):
    loop, row, audio, _ = _distill_loop(agent_loop, teacher_forced=False)
    output = asyncio.run(loop.generate_row(row, {}, validate=False))
    assert output.response_ids == [20, 21]
    assert output.multi_modal_data["audios"][0] is audio
    assert output.extra_fields["asr_inference_prompt_ids"] == [10, 99, 11]


def test_distillation_rejects_multi_segment_rows(agent_loop):
    loop, row, _, _ = _distill_loop(agent_loop, teacher_forced=True)
    kwargs = {**row, "reward_model": {"gt_output": "pseudo"}, "asr_segments": [{}, {}]}
    with pytest.raises(ValueError, match="single-segment"):
        asyncio.run(loop.run({}, asr_validate=False, **kwargs))


@pytest.mark.parametrize("validate", [False, True])
def test_teacher_scores_inference_prompt_with_audio_and_realigns(agent_loop, validate):
    worker = agent_loop["ASRWorker"]()
    worker.distillation_enabled = True
    k = 2
    inference_ids, expanded_len, response = [10, 99, 11], 5, [40, 41, 101]
    teacher_len = len(inference_ids) + len(response)
    teacher_rows = [[100 + 10 * r + c for c in range(k)] for r in range(teacher_len)]
    client = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                extra_fields={
                    "prompt_ids": teacher_rows,
                    "prompt_logprobs": [[-float(v) / 1000 for v in row] for row in teacher_rows],
                }
            )
        )
    )
    teacher_config = SimpleNamespace(inference=SimpleNamespace(temperature=1.0))
    loss_config = SimpleNamespace(topk=k, loss_settings=SimpleNamespace(use_topk=True))
    worker.teacher_server_manager = SimpleNamespace(
        _resolve_teacher_key=lambda key: "default",
        teacher_client={"default": client},
        teacher_model_configs={"default": teacher_config},
        distillation_loss_config=loss_config,
    )
    audio = (object(), 16000)
    output = SimpleNamespace(
        multi_modal_data={"audios": [audio]},
        extra_fields={"asr_inference_prompt_ids": inference_ids},
    )
    asyncio.run(worker._compute_teacher_logprobs(output, list(range(expanded_len)), response, validate=validate))
    assert "asr_inference_prompt_ids" not in output.extra_fields
    if validate:
        client.generate.assert_not_called()
        assert "teacher_ids" not in output.extra_fields
        return
    request = client.generate.call_args.kwargs
    assert request["prompt_ids"] == inference_ids + response
    assert request["audio_data"][0] is audio
    assert request["sampling_params"] == {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": k}
    ids = output.extra_fields["teacher_ids"]
    assert ids.shape == (expanded_len + len(response), k)
    for j in range(len(response)):
        assert ids[expanded_len - 1 + j].tolist() == teacher_rows[len(inference_ids) - 1 + j]
    assert output.extra_fields["teacher_logprobs"].dtype == torch.float32


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("mask", [False, True])
def test_opd_masks_student_format_header(agent_loop, mask, validate):
    loop, row, _, _ = _distill_loop(agent_loop, teacher_forced=False)
    loop.config.opd = {"teacher_prefix": "student", "mask_format_tokens": mask}
    pieces = {20: "<VERBATIM>", 21: "hi"}
    loop.tokenizer.decode.side_effect = lambda ids, **kwargs: "".join(pieces[i] for i in ids)
    output = asyncio.run(loop.generate_row(row, {}, validate=validate))
    assert output.response_ids == [20, 21]
    if mask and not validate:
        assert output.extra_fields["asr_format_len"] == 1
        assert output.extra_fields["asr_format_leftover"] == ""
        assert output.response_mask == [0, 1]
    else:
        # Validation (and the ReMax greedy baseline) never masks.
        assert output.response_mask == [1, 1] and "asr_format_len" not in output.extra_fields


def test_without_opd_config_response_mask_is_unchanged(agent_loop):
    loop, row, _, _ = _distill_loop(agent_loop, teacher_forced=False)
    loop.tokenizer.decode.side_effect = lambda ids, **kwargs: "<VERBATIM>"
    output = asyncio.run(loop.generate_row(row, {}, validate=False))
    assert output.response_mask == [1, 1] and "asr_format_len" not in output.extra_fields


@pytest.mark.parametrize("format_len,leftover", [(0, ""), (2, ""), (2, "In")])
def test_native_teacher_prefix_replaces_student_header(agent_loop, format_len, leftover):
    worker = agent_loop["ASRWorker"]()
    worker.distillation_enabled = True
    worker.config = OmegaConf.create({"opd": {"teacher_prefix": "native", "mask_format_tokens": True}})
    native, leftover_ids = [7, 8, 9], [5, 6]
    worker.tokenizer = SimpleNamespace(
        encode=Mock(side_effect=lambda text, **kwargs: leftover_ids if text == "In" else native)
    )
    extra_leftover = leftover_ids if leftover else []
    k = 1
    inference_ids, expanded_len, response = [10, 99, 11], 5, [60, 61, 40, 41, 101]
    body = response[format_len:]
    teacher_len = len(inference_ids) + len(native) + len(extra_leftover) + len(body)
    teacher_rows = [[100 + r] for r in range(teacher_len)]
    client = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                extra_fields={"prompt_ids": teacher_rows, "prompt_logprobs": [[-0.5] for _ in teacher_rows]}
            )
        )
    )
    worker.teacher_server_manager = SimpleNamespace(
        _resolve_teacher_key=lambda key: "default",
        teacher_client={"default": client},
        teacher_model_configs={"default": SimpleNamespace(inference=SimpleNamespace(temperature=1.0))},
        distillation_loss_config=SimpleNamespace(topk=k, loss_settings=SimpleNamespace(use_topk=False)),
    )
    output = SimpleNamespace(
        multi_modal_data={"audios": [(object(), 16000)]},
        extra_fields={
            "asr_inference_prompt_ids": inference_ids,
            "asr_format_len": format_len,
            "asr_format_leftover": leftover,
        },
    )
    asyncio.run(worker._compute_teacher_logprobs(output, list(range(expanded_len)), response, validate=False))
    assert client.generate.call_args.kwargs["prompt_ids"] == inference_ids + native + extra_leftover + body
    ids = output.extra_fields["teacher_ids"]
    assert ids.shape == (expanded_len + len(response), k)
    teacher_prompt_len = len(inference_ids) + len(native) + len(extra_leftover)
    for j in range(len(body)):
        assert ids[expanded_len + format_len - 1 + j].tolist() == teacher_rows[teacher_prompt_len - 1 + j]
    assert not ids[: expanded_len + format_len - 1].any()


def test_colocated_teacher_rollout_drops_vllm_teacher_inputs(agent_loop):
    loop, row, _, expanded_ids = _distill_loop(agent_loop, teacher_forced=False)
    loop.config.distillation.teacher_placement = "colocated"
    output = asyncio.run(loop.generate_row(row, {}, validate=False))
    # The colocated teacher reuses the student's expanded prompt and audio features.
    assert output.prompt_ids == expanded_ids
    assert "audios" not in output.multi_modal_data
    assert "asr_inference_prompt_ids" not in output.extra_fields
    assert set(output.multi_modal_data) == {"multi_modal_inputs"}


@pytest.mark.parametrize("prefix", ["student", "native"])
@pytest.mark.parametrize("format_len,leftover", [(0, ""), (2, ""), (2, "In")])
def test_colocated_teacher_records_teacher_response_without_scoring(agent_loop, prefix, format_len, leftover):
    worker = agent_loop["ASRWorker"]()
    worker.distillation_enabled = True
    worker.colocated_teacher = True
    worker.config = OmegaConf.create({"opd": {"teacher_prefix": prefix, "mask_format_tokens": True}})
    native, leftover_ids = [7, 8, 9], [5, 6]
    worker.tokenizer = SimpleNamespace(
        encode=Mock(side_effect=lambda text, **kwargs: leftover_ids if text == "In" else native)
    )
    worker.teacher_server_manager = None  # must not be used
    response = [60, 61, 40, 41, 101]
    output = SimpleNamespace(
        multi_modal_data={"multi_modal_inputs": {}},
        extra_fields={"asr_format_len": format_len, "asr_format_leftover": leftover},
    )
    asyncio.run(worker._compute_teacher_logprobs(output, list(range(5)), response, validate=False))
    assert "teacher_logprobs" not in output.extra_fields
    if prefix == "native":
        expected = native + (leftover_ids if leftover else []) + response[format_len:]
        assert output.extra_fields["teacher_responses"] == expected
        assert output.extra_fields["teacher_response_skip"] == format_len
    else:
        assert output.extra_fields["teacher_responses"] == response
        assert output.extra_fields["teacher_response_skip"] == 0


def test_colocated_teacher_skips_validation(agent_loop):
    worker = agent_loop["ASRWorker"]()
    worker.distillation_enabled = True
    worker.colocated_teacher = True
    output = SimpleNamespace(multi_modal_data={}, extra_fields={})
    asyncio.run(worker._compute_teacher_logprobs(output, [1, 2], [3], validate=True))
    assert output.extra_fields == {}
