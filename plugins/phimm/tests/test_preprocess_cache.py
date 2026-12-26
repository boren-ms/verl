# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import json
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from test_agent_loop import agent_loop as loop_namespace  # noqa: F401


@pytest.fixture
def agent_loop(loop_namespace):  # noqa: F811
    return SimpleNamespace(**loop_namespace)


@pytest.mark.parametrize("value,expected", [(None, 1024), ("128", 128), ("1", 1)])
def test_cache_capacity_environment(request, monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ASR_PREPROCESS_CACHE_SIZE", raising=False)
    else:
        monkeypatch.setenv("ASR_PREPROCESS_CACHE_SIZE", value)
    namespace = request.getfixturevalue("loop_namespace")
    assert namespace["_PREPROCESS_CACHE_SIZE"] == expected


@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "nan", "invalid"])
def test_cache_capacity_rejects_invalid_values(request, monkeypatch, value):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE_SIZE", value)
    with pytest.raises(ValueError):
        request.getfixturevalue("loop_namespace")


def test_cache_capacity_evicts_least_recently_used(request, monkeypatch):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1")
    monkeypatch.setenv("ASR_PREPROCESS_CACHE_SIZE", "2")
    namespace = request.getfixturevalue("loop_namespace")
    calls = []

    async def compute(key):
        calls.append(key)
        return key

    async def main():
        async def get(key):
            return await namespace["_shared"]((key,), lambda: compute(key))

        for key in ["a", "b", "a", "c"]:
            assert await get(key) == key
        assert [key[-1] for key in namespace["_preprocess_cache"]] == ["a", "c"]
        assert await get("b") == "b"
        assert len(namespace["_preprocess_cache"]) == 2

    asyncio.run(main())
    assert calls == ["a", "b", "c", "b"]


def test_capacity_128_preserves_concurrent_values(request, monkeypatch):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1")
    monkeypatch.setenv("ASR_PREPROCESS_CACHE_SIZE", "128")
    namespace = request.getfixturevalue("loop_namespace")
    expected = torch.arange(80 * 16, dtype=torch.float32).reshape(1, 16, 80)
    calls = []

    async def compute():
        calls.append(1)
        await asyncio.sleep(0)
        return {"input_audio_embeds": expected.clone()}

    async def main():
        outputs = await asyncio.gather(*(namespace["_shared"](("k",), compute) for _ in range(9)))
        copies = [namespace["_copy_features"](output) for output in outputs]
        for output in outputs + copies:
            assert torch.equal(output["input_audio_embeds"], expected)
        copies[0]["input_audio_embeds"].add_(1)
        for output in outputs + copies[1:]:
            assert torch.equal(output["input_audio_embeds"], expected)

    asyncio.run(main())
    assert calls == [1]


def test_plain_and_selector_sources_are_keyed(agent_loop):
    assert agent_loop._audio_source_key({"audio_path": "/a.wav"}) is not None
    assert agent_loop._audio_source_key({"audio_path": '{"audio_path": "/a.wav", "start": 1, "end": 2}'}) is not None
    assert agent_loop._audio_source_key({"audio_path": "/a.wav"}) != agent_loop._audio_source_key(
        {"audio_path": "/b.wav"}
    )


@pytest.mark.parametrize(
    "row",
    [
        {"audio_path": '{"audio_path": "/a.wav", "snr": [5, 20]}'},
        {"audio_path": {"audio_path": "/a.wav", "reverb": {"rir_path": "/r.wav"}}},
        {"audio": [0.0, 0.1], "sr": 16000},
        {},
    ],
)
def test_augmented_inline_or_missing_sources_are_not_shared(agent_loop, row):
    assert agent_loop._audio_source_key(row) is None


def test_shared_runs_once_per_key_and_recovers_from_errors(agent_loop, monkeypatch):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1")
    calls = []

    async def compute(value):
        calls.append(value)
        await asyncio.sleep(0.01)
        if value == "bad":
            raise ValueError("boom")
        return {"x": torch.ones(2)}

    async def main():
        agent_loop._preprocess_cache.clear()
        outs = await asyncio.gather(*[agent_loop._shared(("k",), lambda: compute("ok")) for _ in range(9)])
        assert calls == ["ok"] and all(o is outs[0] for o in outs)
        copies = [agent_loop._copy_features(o) for o in outs]
        copies[0]["x"].add_(1)
        assert torch.equal(outs[0]["x"], torch.ones(2)) and torch.equal(copies[1]["x"], torch.ones(2))

        for _ in range(2):
            with pytest.raises(ValueError):
                await agent_loop._shared(("b",), lambda: compute("bad"))
        assert calls.count("bad") == 2  # failures are not cached

        await agent_loop._shared(None, lambda: compute("nokey"))
        await agent_loop._shared(None, lambda: compute("nokey"))
        assert calls.count("nokey") == 2

    asyncio.run(main())


def test_cache_is_opt_in(agent_loop, monkeypatch):
    monkeypatch.delenv("ASR_PREPROCESS_CACHE", raising=False)
    calls = []

    async def compute():
        calls.append(1)
        return 1

    async def main():
        agent_loop._preprocess_cache.clear()
        await asyncio.gather(*[agent_loop._shared(("k",), compute) for _ in range(3)])

    asyncio.run(main())
    assert len(calls) == 3


@pytest.mark.parametrize(
    "settings",
    [{"snr": [5, 20]}, {"reverb": {"rir_path": "/r.wav"}}, {"atempo": [0.8, 1.2]}, {"aresample": [8000, 16000]}],
)
def test_random_augmentation_gets_nine_independent_draws(agent_loop, monkeypatch, settings):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1")
    row = {"audio_path": {"audio_path": "/a.wav", **settings}}
    draws = []

    async def compute():
        draws.append(len(draws))
        return draws[-1]

    async def main():
        key = agent_loop._audio_source_key(row)
        assert key is None
        return await asyncio.gather(*[agent_loop._shared(key, compute) for _ in range(9)])

    assert asyncio.run(main()) == list(range(9))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("augmented", [False, True])
def test_generate_row_shares_only_deterministic_inputs(agent_loop, monkeypatch, enabled, augmented):
    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1" if enabled else "0")
    loop = agent_loop.ASRAgentLoop()
    loop.config = SimpleNamespace(data=SimpleNamespace(max_audio_dur=None, prompt_key="prompt", get=lambda k, d: d))
    loop.rollout_config = SimpleNamespace(prompt_length=32)
    loop.processor = Mock(
        side_effect=lambda **kwargs: {
            "input_ids": torch.tensor([[10, 11]]),
            "input_audio_embeds": torch.ones(1, 2, 3),
        }
    )
    loop.processor.chat_template = "template"
    loop.processor.apply_chat_template.return_value = "task<audio>"
    loop.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [10, 11])
    loop.server_manager = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(token_ids=[20], log_probs=[-0.1], extra_fields={}))
    )
    namespace = loop.generate_row.__globals__
    loader = Mock(side_effect=lambda *args: torch.ones(8))
    monkeypatch.setitem(namespace, "load_audio", loader)
    monkeypatch.setitem(namespace, "sampling_params_for_row", lambda *args, **kwargs: {})
    source = {"audio_path": "/a.wav", "snr": [5, 20]} if augmented else "/a.wav"
    row = {"audio_path": source, "prompt": [{"role": "user", "content": "task"}]}

    async def main():
        agent_loop._preprocess_cache.clear()
        return await asyncio.gather(*[loop.generate_row(row, {}, validate=False) for _ in range(9)])

    outputs = asyncio.run(main())
    expected = 1 if enabled and not augmented else 9
    assert loader.call_count == loop.processor.call_count == expected
    assert loop.server_manager.generate.call_count == 9
    features = [output.multi_modal_data["multi_modal_inputs"]["input_audio_embeds"] for output in outputs]
    features[0].add_(1)
    for feature in features[1:]:
        torch.testing.assert_close(feature, torch.ones_like(feature))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("outer_json", [False, True])
@pytest.mark.parametrize(
    "settings",
    [{"snr": [5, 20]}, {"reverb": {"rir_path": "/r.wav"}}, {"atempo": [0.8, 1.2]}],
)
def test_nested_augmentation_uses_nine_loader_draws(agent_loop, monkeypatch, enabled, depth, outer_json, settings):
    from recipe.phimm.utils import audio

    monkeypatch.setenv("ASR_PREPROCESS_CACHE", "1" if enabled else "0")
    source = {"audio_path": "/a.wav", **settings}
    for _ in range(depth):
        source = {"audio_path": json.dumps(source)}
    if outer_json:
        source = json.dumps(source)
    row = {"audio_path": source}
    assert agent_loop._audio_source_key(row) is None

    # Keep the real recursive loader; only replace file I/O and augmentation draws.
    monkeypatch.setattr(audio, "sf_read", lambda path: (np.zeros(3200, dtype=np.float32), 16000))
    draws = []
    lock = Lock()

    def augment(data, sr, settings):
        if settings:
            with lock:
                draws.append(len(draws) + 1)
                data = np.full_like(data, draws[-1])
        return data, sr

    monkeypatch.setattr(audio, "postprocess_audio", augment)

    async def compute():
        return await asyncio.to_thread(audio.load_audio, row)

    async def main():
        agent_loop._preprocess_cache.clear()
        key = agent_loop._audio_source_key(row)
        return await asyncio.gather(*[agent_loop._shared(key, compute) for _ in range(9)])

    outputs = asyncio.run(main())
    assert len(draws) == 9
    assert sorted(float(output[0][0]) for output in outputs) == list(range(1, 10))


@pytest.mark.parametrize("depth", [1, 3])
def test_nested_deterministic_sources_remain_cacheable(agent_loop, depth):
    source = {"audio_path": "/a.wav", "start": 1, "end": 2}
    for _ in range(depth):
        source = {"audio_path": json.dumps(source)}
    assert agent_loop._audio_source_key({"audio_path": source}) is not None


def test_nested_invalid_source_is_not_cached(agent_loop):
    assert agent_loop._audio_source_key({"audio_path": {"audio_path": "{invalid JSON"}}) is None
