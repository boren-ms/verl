"""Clean-teacher distillation and reference-SFT arithmetic and pairing (CPU only)."""

import math

import pytest
import torch
from omegaconf import OmegaConf

from recipe.phimm.agentic.clean_teacher import (
    TEACHER_FIELD,
    clean_audio_row,
    combine_advantages,
    distill_token_rewards,
    oracle_summary,
    reference_response_ids,
    response_prompt_logprobs,
    teacher_options,
    teacher_prompt_ids,
)
from recipe.phimm.agentic.clean_teacher_trainer import distill_rows


def vllm_prompt_logprobs(token_ids, logprob_of):
    """Mimic extract_prompt_logprobs(num_prompt_logprobs=0) for a scored prompt."""
    ids = [[token] for token in token_ids[1:]] + [[0]]
    values = [[logprob_of(index + 1, token)] for index, token in enumerate(token_ids[1:])] + [[0.0]]
    return ids, values


def test_response_slice_uses_shifted_entries():
    prompt = [101, 102, 103, 104]
    response = [7, 8, 9]
    ids, values = vllm_prompt_logprobs(prompt + response, lambda position, token: -0.1 * position)
    # Response token k sits at position len(prompt)+k and is scored by entry position-1.
    assert response_prompt_logprobs(ids, values, response) == pytest.approx([-0.4, -0.5, -0.6])


def test_response_slice_independent_of_audio_expansion():
    # vLLM expands one audio marker into many placeholder tokens; the slice is end-relative.
    response = [5, 6]
    short = vllm_prompt_logprobs([1, 2] + response, lambda position, token: -float(token))
    long = vllm_prompt_logprobs([1] + [99] * 50 + [2] + response, lambda position, token: -float(token))
    assert response_prompt_logprobs(*short, response) == response_prompt_logprobs(*long, response) == [-5.0, -6.0]


def test_response_slice_rejects_misaligned_tokens():
    ids, values = vllm_prompt_logprobs([1, 2, 3, 4, 5], lambda position, token: -1.0)
    with pytest.raises(ValueError, match="do not match"):
        response_prompt_logprobs(ids, values, [3, 4])
    with pytest.raises(ValueError, match="scored entries"):
        response_prompt_logprobs(ids[:2], values[:2], [4, 5])
    with pytest.raises(ValueError, match="non-empty"):
        response_prompt_logprobs(ids, values, [])


def test_response_slice_rejects_invalid_logprobs():
    ids, values = vllm_prompt_logprobs([1, 2, 3], lambda position, token: math.nan)
    with pytest.raises(ValueError, match="finite"):
        response_prompt_logprobs(ids, values, [3])


def test_token_reward_is_teacher_minus_student_inside_mask():
    teacher = torch.tensor([-0.1, -2.0, -0.5, -9.0])
    student = torch.tensor([-0.3, -0.5, -0.5, -1.0])
    mask = torch.tensor([1, 1, 1, 0])
    reward = distill_token_rewards(teacher, student, mask)
    assert reward.tolist() == pytest.approx([0.2, -1.5, 0.0, 0.0])


def test_token_reward_has_no_gradient_path():
    teacher = torch.tensor([-0.1], requires_grad=True)
    student = torch.tensor([-0.3], requires_grad=True)
    assert not distill_token_rewards(teacher, student, torch.ones(1)).requires_grad


def test_combined_advantage_d1_d2():
    wer = torch.full((3,), 0.4)
    reward = torch.tensor([0.2, -1.5, 0.0])
    mask = torch.tensor([1, 1, 0])
    d1 = combine_advantages(wer, reward, mask, wer_weight=0.0, distill_coef=1.0)
    d2 = combine_advantages(wer, reward, mask, wer_weight=1.0, distill_coef=0.5)
    assert d1.tolist() == pytest.approx([0.2, -1.5, 0.0])
    assert d2.tolist() == pytest.approx([0.5, -0.35, 0.0])
    with pytest.raises(ValueError):
        combine_advantages(wer, reward[:2], mask, wer_weight=1.0, distill_coef=1.0)


def test_distill_rows_pairs_each_sample_with_its_own_teacher():
    advantages = [torch.full((2,), 1.0), torch.full((3,), -1.0), torch.full((1,), 5.0)]
    masks = [torch.ones(2, dtype=torch.int64), torch.ones(3, dtype=torch.int64), torch.ones(1, dtype=torch.int64)]
    students = [torch.tensor([-1.0, -1.0]), torch.tensor([-0.5, -0.5, -0.5]), torch.tensor([-3.0])]
    extras = [{TEACHER_FIELD: [-0.5, -2.0]}, {TEACHER_FIELD: [-0.5, -0.4, -1.5]}, {}]
    rows, rewards, teachers = distill_rows(
        advantages, masks, students, extras, [False, False, True], wer_weight=1.0, distill_coef=2.0
    )
    assert rewards[0].tolist() == pytest.approx([0.5, -1.0])
    assert rows[0].tolist() == pytest.approx([2.0, -1.0])
    assert rows[1].tolist() == pytest.approx([-1.0, -0.8, -3.0])
    # Padding samples have no teacher entry and receive no distillation reward.
    assert rows[2].tolist() == [5.0] and rewards[2].tolist() == [0.0]
    assert teachers[1].tolist() == pytest.approx([-0.5, -0.4, -1.5])


def test_distill_rows_rejects_missing_or_misaligned_teacher():
    advantage, mask, student = torch.zeros(2), torch.ones(2), torch.zeros(2)
    with pytest.raises(ValueError, match="no clean-teacher"):
        distill_rows([advantage], [mask], [student], [{}], [False], wer_weight=0.0, distill_coef=1.0)
    with pytest.raises(ValueError, match="differ"):
        distill_rows(
            [advantage], [mask], [student], [{TEACHER_FIELD: [-1.0]}], [False], wer_weight=0.0, distill_coef=1.0
        )


def test_clean_row_uses_paired_original_path_only():
    noisy = {
        "audio_path": "az://x/train_1367step/shards/000/audio.zip!64:508044",
        "audio": {"array": [0.5, 0.5], "sampling_rate": 16000},
        "extra_info": {"id": "6019-3185-0069", "original_audio_path": "az://x/LibriSpeech/6019-3185-0069.flac"},
    }
    assert clean_audio_row(noisy) == {"audio_path": "az://x/LibriSpeech/6019-3185-0069.flac"}


def test_clean_row_rejects_missing_or_identical_path():
    with pytest.raises(ValueError, match="non-empty"):
        clean_audio_row({"audio_path": "a.wav", "extra_info": {"id": "u1"}})
    with pytest.raises(ValueError, match="equals"):
        clean_audio_row({"audio_path": "a.wav", "extra_info": {"original_audio_path": "a.wav"}})


def test_verl_format_carries_clean_path_for_pairing():
    datasets = pytest.importorskip("datasets")
    from recipe.phimm.data.dataset import verl_format_ds

    rows = datasets.Dataset.from_list(
        [
            {
                "id": "u1",
                "text": "hello",
                "prompt": "p",
                "gt_output": "g",
                "audio_path": "noisy/u1.wav",
                "original_audio_path": "clean/u1.flac",
            },
            {
                "id": "u2",
                "text": "world",
                "prompt": "p",
                "gt_output": "g",
                "audio_path": "noisy/u2.wav",
                "original_audio_path": "clean/u2.flac",
            },
        ]
    )
    formatted = verl_format_ds(rows, prompt_key="prompt", extra_keys=["id", "original_audio_path"])
    for record in formatted:
        info = record["extra_info"]
        assert clean_audio_row(record) == {"audio_path": f"clean/{info['id']}.flac"}
        assert record["audio_path"] == f"noisy/{info['id']}.wav"


def test_teacher_options_defaults_and_validation():
    assert teacher_options(OmegaConf.create({}))["mode"] == "off"
    options = teacher_options(OmegaConf.create({"asr": {"clean_teacher": {"mode": "distill", "wer_weight": 0}}}))
    assert options["distill_coef"] == 1.0 and options["student_logprob"] == "rollout"
    for bad in ({"mode": "kd"}, {"mode": "distill", "distill_coef": 0}, {"mode": "distill", "wer_weight": -1}):
        with pytest.raises(ValueError):
            teacher_options(OmegaConf.create({"asr": {"clean_teacher": bad}}))


class FakeChat:
    """Renders an assistant turn exactly where the generation prompt ends."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        text = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return text + ("<|assistant|>" if add_generation_prompt else "")


class DivergingChat(FakeChat):
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        text = super().apply_chat_template(messages, add_generation_prompt, tokenize)
        return text if add_generation_prompt else "<|system|>" + text


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def test_reference_response_matches_native_sft_suffix():
    tokenizer = FakeTokenizer()
    messages = [{"role": "user", "content": "<|audio_1|>Transcribe"}]
    chat = FakeChat()
    prompt = chat.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = reference_response_ids(chat, tokenizer, messages, prompt, "hi there")
    # Same suffix rule as recipe.phimm.sft.dataset: target plus end-of-turn tokens.
    assert "".join(map(chr, ids)) == "hi there<|end|>"
    with pytest.raises(ValueError, match="non-empty"):
        reference_response_ids(chat, tokenizer, messages, prompt, "")
    with pytest.raises(ValueError, match="changes the prompt"):
        reference_response_ids(DivergingChat(), tokenizer, messages, prompt, "hi")


def test_oracle_summary_best_of_k():
    summary = oracle_summary([(3, 20), (1, 20), (2, 20)])
    assert summary == {"oracle_best_err": 1.0, "oracle_mean_err": 2.0, "oracle_ref": 20.0, "oracle_k": 3.0}
    with pytest.raises(ValueError, match="different references"):
        oracle_summary([(1, 20), (1, 21)])


class MergingTokenizer:
    """Greedy longest-match tokenizer whose vocabulary merges text across the audio marker."""

    vocab = {"a<": 1, "a": 2, "<audio>": 3, ">b": 4, "b": 5, "<": 6, ">": 7, "audio": 8}

    def encode(self, text, add_special_tokens=False):
        ids, position = [], 0
        while position < len(text):
            piece = max((p for p in self.vocab if text.startswith(p, position)), key=len)
            ids.append(self.vocab[piece])
            position += len(piece)
        return ids


def test_teacher_prompt_keeps_marker_tokens_and_response_ids():
    tokenizer = MergingTokenizer()
    # Encoding the whole prompt merges the marker with its neighbours (no [3] in the IDs).
    assert 3 not in tokenizer.encode("a<audio>b")
    ids = teacher_prompt_ids(tokenizer, "a<audio>b", [42, 43])
    assert ids == [2, 3, 5, 42, 43]
    with pytest.raises(ValueError, match="exactly one"):
        teacher_prompt_ids(tokenizer, "a<audio><audio>", [42])


def test_distill_requires_unmerged_lora_adapter():
    from omegaconf import OmegaConf

    from recipe.phimm.agentic.clean_teacher import teacher_options

    def config(lora_rank, merge):
        return OmegaConf.create(
            {
                "asr": {"clean_teacher": {"mode": "distill"}},
                "actor_rollout_ref": {"model": {"lora_rank": lora_rank, "lora": {"rank": 0, "merge": merge}}},
            }
        )

    assert teacher_options(config(320, False))["mode"] == "distill"
    with pytest.raises(ValueError, match="unmerged LoRA"):
        teacher_options(config(320, True))
    with pytest.raises(ValueError, match="unmerged LoRA"):
        teacher_options(config(0, False))


def test_paired_audio_keys_follow_the_engine_feature_consistency_inputs():
    from recipe.phimm.agentic.clean_teacher import paired_audio_keys

    def config(mode, inputs):
        feature = {"coef": 1.0, "module": "embed_tokens_extend.encoder", "builder": "m:f", "inputs": inputs}
        return OmegaConf.create(
            {
                "asr": {"clean_teacher": {"mode": mode}},
                "actor_rollout_ref": {"actor": {"fsdp_config": {"feature_consistency": feature if inputs else {}}}},
            }
        )

    assert paired_audio_keys(config("sft", None)) == []
    assert paired_audio_keys(OmegaConf.create({"asr": {}})) == []
    assert paired_audio_keys(config("sft", ["clean_input_audio_embeds", "clean_audio_attention_mask"])) == [
        ("clean_input_audio_embeds", "input_audio_embeds"),
        ("clean_audio_attention_mask", "audio_attention_mask"),
    ]
    with pytest.raises(ValueError, match="clean_"):
        paired_audio_keys(config("sft", ["input_audio_embeds"]))
    with pytest.raises(ValueError, match="mode=sft"):
        paired_audio_keys(config("off", ["clean_input_audio_embeds"]))
