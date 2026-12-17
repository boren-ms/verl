import asyncio

import pytest
import torch

agent_loop = pytest.importorskip("recipe.phimm.agentic.agent_loop")


def test_plain_sources_are_keyed():
    assert agent_loop._audio_source_key({"audio_path": "/a.wav"}) is not None
    assert agent_loop._audio_source_key({"audio_path": "/a.wav;/b.wav#0%:50%"}) is not None
    assert agent_loop._audio_source_key({"audio_path": "/a.wav"}) != agent_loop._audio_source_key(
        {"audio_path": "/b.wav"}
    )


@pytest.mark.parametrize(
    "row",
    [
        {"audio_path": '{"audio_path": "/a.wav", "snr": [5, 20]}'},
        # nested: the outer spec has no augmentation, the inner one does
        {"audio_path": '{"audio_path": "{\\"audio_path\\": \\"/a.wav\\", \\"snr\\": [5, 20]}", "start": 1}'},
        {"audio_path": {"audio_path": '{"audio_path": "/a.wav", "reverb": {"rir_path": "/r.wav"}}'}},
        # any spec is conservatively not shared, even a pure time selection
        {"audio_path": '{"audio_path": "/a.wav", "start": 1, "end": 2}'},
        {"audio_path": {"audio_path": "/a.wav", "reverb": {"rir_path": "/r.wav"}}},
        {"audio": [0.0, 0.1], "sr": 16000},
        {},
    ],
)
def test_augmented_inline_or_missing_sources_are_not_shared(row):
    assert agent_loop._audio_source_key(row) is None


def test_shared_runs_once_per_key_and_recovers_from_errors(monkeypatch):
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


def test_cache_is_opt_in(monkeypatch):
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
