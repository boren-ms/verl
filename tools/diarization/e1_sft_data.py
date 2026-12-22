"""E1 金标response-only SFT；六个真空参考保留为EOS监督。"""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler


def epoch_indices(size, rank, world_size=8):
    if size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid epoch dimensions")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(0)).tolist()
    order.extend([-1] * (-size % world_size))
    return order[rank::world_size]


class OneEpochSampler(Sampler):
    def __init__(self, dataset, rank, world_size):
        self.indices = epoch_indices(len(dataset), rank, world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        if epoch != 0:
            raise ValueError("E1 forbids a second epoch")


class MOSSSFTDataset(Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor, max_samples=-1):
        if max_samples != -1:
            raise ValueError("E1 must consume every gold window exactly once")
        self.rows = [json.loads(line) for line in Path(parquet_files).read_text().splitlines() if line.strip()]
        if len(self.rows) != 1768 or len({row["id"] for row in self.rows}) != 1768:
            raise ValueError("E1 requires all 1768 unique windows")
        if any(not isinstance(row.get("target"), str) for row in self.rows):
            raise ValueError("Missing gold target")
        empty = [row for row in self.rows if not row["target"].strip()]
        if len(empty) != 6 or any(row["segments"] for row in empty):
            raise ValueError("E1 empty targets must be the six audited empty references")
        self.tokenizer, self.processor, self.config = tokenizer, processor, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index == -1:
            # 尾批的独立零损失占位，不重复真实训练窗；保持所有 rank 参与 FSDP。
            ids = torch.tensor([self.tokenizer.eos_token_id] * 2, dtype=torch.long)
            return {
                "input_ids": ids,
                "position_ids": torch.arange(2),
                "loss_mask": torch.zeros_like(ids),
                "multi_modal_inputs": {},
                "row_id": "__tail_padding__",
            }
        if not 0 <= index < len(self.rows):
            raise IndexError(index)
        import moss_transcribe_diarize.inference_utils as iu

        from recipe.phimm.utils.audio import load_audio, set_chunk_load_mode

        set_chunk_load_mode("indexed")
        row = self.rows[index]
        wav, sample_rate = load_audio({"audio_path": row["audio_path"]})
        if sample_rate != 16000 or abs(len(wav) / sample_rate - row["audio_length"]) >= 0.002:
            raise ValueError("Audio range differs from frozen v2 window")
        messages = iu.build_transcription_messages("window")
        prefix = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = self.processor.apply_chat_template(
            [*messages, {"role": "assistant", "content": row["target"]}], tokenize=False, add_generation_prompt=False
        )
        if not full.startswith(prefix):
            raise ValueError("Assistant template changes the official prompt")
        inputs = dict(self.processor(text=[prefix], audio=[wav], return_tensors="pt"))
        prompt = inputs.pop("input_ids")[0]
        inputs.pop("attention_mask", None)
        if set(inputs) != {"input_features", "audio_feature_lengths", "audio_chunk_mapping"}:
            raise ValueError(f"Unexpected MOSS processor fields: {set(inputs)}")
        suffix = (
            self.tokenizer.encode(full[len(prefix) :], add_special_tokens=False)
            if row["target"]
            else [self.tokenizer.eos_token_id]
        )
        if not suffix:
            raise ValueError("Empty assistant target tokens")
        response = torch.tensor(suffix, dtype=prompt.dtype)
        ids = torch.cat((prompt, response))
        if ids.numel() > self.config.max_length:
            raise ValueError(f"No truncation allowed: {row['id']} has {ids.numel()} tokens")
        return {
            "input_ids": ids,
            "position_ids": torch.arange(ids.numel()),
            "loss_mask": torch.cat((torch.zeros_like(prompt), torch.ones_like(response))),
            "multi_modal_inputs": inputs,
            "row_id": row["id"],
        }
