"""单 epoch 尾批、恢复、MOSS 音频参数及监督 mask 的行为测试。"""

import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from d2_sft_data import MOSSSFTDataset, OneEpochSampler, epoch_indices
from torchdata.stateful_dataloader import StatefulDataLoader


@pytest.mark.parametrize("size", [400, 401, 799, 800, 1768])
def test_one_epoch_has_no_duplicate_or_omitted_real_rows(size):
    ranks = [epoch_indices(size, rank) for rank in range(8)]
    assert len({len(rows) for rows in ranks}) == 1
    all_rows = [index for rows in ranks for index in rows]
    assert sorted(index for index in all_rows if index >= 0) == list(range(size))
    assert all_rows.count(-1) == -size % 8
    assert ranks == [epoch_indices(size, rank) for rank in range(8)]


def test_stateful_resume_does_not_repeat_or_omit_rows():
    dataset = list(range(401))
    for rank in range(8):
        loader = StatefulDataLoader(dataset, sampler=OneEpochSampler(dataset, rank, 8), batch_size=1, num_workers=0)
        iterator = iter(loader)
        prefix = [next(iterator).item() for _ in range(25)]
        state = loader.state_dict()
        expected = [row.item() for row in iterator]
        resumed = StatefulDataLoader(dataset, sampler=OneEpochSampler(dataset, rank, 8), batch_size=1, num_workers=0)
        resumed.load_state_dict(state)
        assert [row.item() for row in resumed] == expected
        assert prefix + expected == [dataset[index] for index in epoch_indices(401, rank)]


def test_processor_uses_audio_and_only_assistant_tokens_receive_loss(tmp_path, monkeypatch):
    iu = ModuleType("moss_transcribe_diarize.inference_utils")
    iu.build_transcription_messages = lambda _: [{"role": "user", "content": "official"}]
    package = ModuleType("moss_transcribe_diarize")
    package.inference_utils = iu
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize", package)
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize.inference_utils", iu)
    import recipe.phimm.utils.audio as audio

    monkeypatch.setattr(audio, "set_chunk_load_mode", lambda _: None)
    monkeypatch.setattr(audio, "load_audio", lambda _: (torch.zeros(16000), 16000))

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "prefix" if len(messages) == 1 else "prefixtarget-end"

        def __call__(self, *, text, audio, return_tensors):
            assert text == ["prefix"] and len(audio) == 1 and return_tensors == "pt"
            return {
                "input_ids": torch.tensor([[10, 11, 12]]),
                "attention_mask": torch.ones(1, 3),
                "input_features": torch.ones(1, 80, 5),
                "audio_feature_lengths": torch.tensor([5]),
                "audio_chunk_mapping": torch.tensor([0]),
            }

    tokenizer = SimpleNamespace(eos_token_id=9, encode=lambda text, **_: [20, 21] if text == "target-end" else [])
    path = tmp_path / "retained.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": str(i), "target": "target", "audio_length": 1, "audio_path": "unused"}) + "\n"
            for i in range(400)
        )
    )
    dataset = MOSSSFTDataset(path, tokenizer, SimpleNamespace(max_length=8), Processor())
    row = dataset[0]
    assert row["input_ids"].tolist() == [10, 11, 12, 20, 21]
    assert row["loss_mask"].tolist() == [0, 0, 0, 1, 1]
    sentinel = dataset[-1]
    assert sentinel["loss_mask"].sum() == 0 and sentinel["multi_modal_inputs"] == {}
    with pytest.raises(IndexError):
        dataset[-2]
    with pytest.raises(ValueError):
        OneEpochSampler(dataset, 0, 8).set_epoch(1)


def test_real_moss_processor_on_archived_window():
    model, archive, data = (os.environ.get(key) for key in ("MOSS_MODEL", "R4_ARCHIVE", "D2_TRAIN_DATA"))
    if not all((model, archive, data)):
        pytest.skip("Set MOSS_MODEL, R4_ARCHIVE and D2_TRAIN_DATA for CPU integration")
    from d2_sample import load_rows
    from transformers import AutoProcessor

    candidate = json.loads((Path(archive) / "raw-0.jsonl").open().readline())
    row = next(row for row in load_rows(Path(data)) if row["id"] == candidate["id"])
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, fix_mistral_regex=True)
    # 只验证真实一条编码；保留门槛及整 epoch 覆盖由独立测试和正式构造器验证。
    dataset = MOSSSFTDataset.__new__(MOSSSFTDataset)
    dataset.rows = [{**row, "target": candidate["raw"]}]
    dataset.processor, dataset.tokenizer = processor, processor.tokenizer
    dataset.config = SimpleNamespace(max_length=69632)
    encoded = dataset[0]
    assert 0 < encoded["loss_mask"].sum() < encoded["input_ids"].numel()
    assert encoded["multi_modal_inputs"]["input_features"].numel() > 0
    print("MOSS_REAL_FEATURES", {key: tuple(value.shape) for key, value in encoded["multi_modal_inputs"].items()})


def test_native_dataset_build_loads_moss_audio_processor(tmp_path):
    model, targets, launch = (os.environ.get(key) for key in ("MOSS_MODEL", "D2_TRAIN_TARGETS", "V2_LAUNCH_CONFIG"))
    if not all((model, targets, launch)):
        pytest.skip("Set MOSS_MODEL, D2_TRAIN_TARGETS and V2_LAUNCH_CONFIG for native CPU integration")
    from d2_sft import D2Trainer, config_for

    from verl.utils.config import omega_conf_to_dataclass

    trainer = D2Trainer.__new__(D2Trainer)
    trainer.config = config_for(
        SimpleNamespace(
            model=Path(model),
            targets=Path(targets),
            v2_config=Path(launch),
            output=tmp_path,
            remote="az://unused/cpu-test",
            run="cpu-dataset-integration",
            resume=None,
            pause_at=5,
            budget=tmp_path / "unused-budget.json",
        )
    )
    trainer.model_config = omega_conf_to_dataclass(trainer.config.model)
    trainer._build_dataset()
    assert trainer.model_config.processor is not None
    assert trainer.train_dataset.processor is trainer.model_config.processor
    encoded = trainer.train_dataset[0]
    assert 0 < encoded["loss_mask"].sum() < encoded["input_ids"].numel()
    assert encoded["multi_modal_inputs"]["input_features"].numel() > 0
