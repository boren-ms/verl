"""E1真实loss mask的CPU契约，覆盖六空窗和严格1768窗/221步。"""

import json
import sys
import types

import numpy as np
import pytest
import torch
from e1_sft_data import MOSSSFTDataset, epoch_indices


def test_epoch_covers_each_gold_window_once():
    order = [epoch_indices(1768, rank) for rank in range(8)]
    assert {len(indices) for indices in order} == {221}
    assert sorted(index for indices in order for index in indices) == list(range(1768))


@pytest.mark.parametrize("empty", [True, False])
def test_eos_only_and_response_mask(tmp_path, monkeypatch, empty):
    fake = types.ModuleType("moss_transcribe_diarize")
    fake.inference_utils = types.ModuleType("moss_transcribe_diarize.inference_utils")
    fake.inference_utils.build_transcription_messages = lambda _: [{"role": "user", "content": "audio"}]
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize", fake)
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize.inference_utils", fake.inference_utils)
    audio = types.ModuleType("recipe.phimm.utils.audio")
    audio.load_audio = lambda _: (np.zeros(16000, dtype=np.float32), 16000)
    audio.set_chunk_load_mode = lambda _: None
    monkeypatch.setitem(sys.modules, "recipe.phimm.utils.audio", audio)
    rows = [
        {
            "id": str(index),
            "target": "" if index < 6 else "gold",
            "audio_length": 1,
            "audio_path": "unused",
            "segments": [] if index < 6 else [{"text": "gold"}],
        }
        for index in range(1768)
    ]
    path = tmp_path / "gold.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))

    class Tokenizer:
        eos_token_id = 123

        def encode(self, text, **kwargs):
            assert text == "gold<eos>\n"
            return [9, 123, 10]

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "prefix" if len(messages) == 1 else "prefix" + messages[-1]["content"] + "<eos>\n"

        def __call__(self, **kwargs):
            return {
                "input_ids": torch.tensor([[7, 8]]),
                "attention_mask": torch.ones((1, 2)),
                **{key: torch.empty(0) for key in ("input_features", "audio_feature_lengths", "audio_chunk_mapping")},
            }

    dataset = MOSSSFTDataset(path, Tokenizer(), types.SimpleNamespace(max_length=69632), Processor())
    result = dataset[0 if empty else 6]
    assert result["input_ids"].tolist() == ([7, 8, 123] if empty else [7, 8, 9, 123, 10])
    assert result["loss_mask"].tolist() == ([0, 0, 1] if empty else [0, 0, 1, 1, 1])
