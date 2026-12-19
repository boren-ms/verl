# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Colocated distillation teacher: batch layout, row alignment and config validation."""

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.trainer.distillation import is_colocated_teacher
from verl.trainer.distillation.colocated import build_teacher_batch, teacher_rows_to_student
from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.utils.config import omega_conf_to_dataclass


def _nested(tensors):
    return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)


def _student_batch(samples):
    """samples: list of (prompt, response, teacher_response, skip); 1D positions."""
    prompts = [torch.tensor(p) for p, _, _, _ in samples]
    responses = [torch.tensor(r) for _, r, _, _ in samples]
    return TensorDict(
        {
            "prompts": _nested(prompts),
            "responses": _nested(responses),
            "position_ids": _nested([torch.arange(len(p) + len(r)) for p, r, _, _ in samples]),
            "teacher_responses": _nested([torch.tensor(t) for _, _, t, _ in samples]),
            "teacher_response_skip": torch.tensor([s for _, _, _, s in samples]),
            "multi_modal_inputs": NonTensorStack(*[{"feat": i} for i in range(len(samples))]),
            "temperature": NonTensorData(1.0),
        },
        batch_size=[len(samples)],
    )


SAMPLES = [
    # prompt (HF-expanded), student response (header + body), teacher response (native + body), skip
    ([1, 2, 3, 4, 5], [60, 61, 40, 41, 101], [7, 8, 9, 40, 41, 101], 2),
    ([1, 2, 3], [62, 42, 101], [7, 8, 9, 5, 42, 101], 1),  # straddling token: leftover [5] re-encoded
    ([1, 2, 3, 4], [43, 44], [43, 44], 0),  # student prefix: teacher scores the response as is
    ([1, 2], [63], [7, 8, 9], 1),  # header-only response: nothing scored
]


def test_teacher_batch_appends_teacher_response_to_student_prompt():
    data = _student_batch(SAMPLES)
    teacher, layout = build_teacher_batch(data)
    for i, (prompt, response, teacher_response, skip) in enumerate(SAMPLES):
        assert teacher["input_ids"][i].tolist() == prompt + teacher_response
        assert teacher["position_ids"][i].tolist() == list(range(len(prompt) + len(teacher_response)))
        assert teacher["responses"][i].tolist() == teacher_response
        assert teacher["loss_mask"][i].tolist() == [1] * len(teacher_response)
        assert layout[i] == (len(prompt), len(response), len(teacher_response), skip)
    assert teacher["multi_modal_inputs"][2] == {"feat": 2}
    assert teacher["temperature"] == 1.0


def test_teacher_batch_extends_multi_axis_positions():
    data = _student_batch(SAMPLES[:1])
    # (3, L) positions: the prompt carries an audio block with non-text positions.
    prompt_positions = torch.tensor([[0, 1, 1, 1, 2], [0, 1, 2, 3, 4], [0, 1, 1, 2, 3]])
    data["position_ids"] = _nested([torch.cat([prompt_positions, prompt_positions[:, -1:] + 1], dim=1)])
    teacher, _ = build_teacher_batch(data)
    positions = teacher["position_ids"].unbind()[0]
    assert positions.shape == (3, 5 + 6)
    assert torch.equal(positions[:, :5], prompt_positions)
    assert positions[:, 5:].tolist() == [[3, 4, 5, 6, 7, 8], [5, 6, 7, 8, 9, 10], [4, 5, 6, 7, 8, 9]]


def test_teacher_batch_rejects_mismatched_body():
    data = _student_batch([([1, 2], [60, 40, 41], [7, 40, 99], 1)])
    with pytest.raises(ValueError, match="must end with"):
        build_teacher_batch(data)


def test_teacher_rows_map_body_tokens_to_student_rows():
    data = _student_batch(SAMPLES)
    _, layout = build_teacher_batch(data)
    # Sentinel log-probs: sample i, teacher row r -> -(1000 * i + r).
    rows = [-(1000.0 * i + torch.arange(p + t, dtype=torch.float32)) for i, (p, _, t, _) in enumerate(layout)]
    out = teacher_rows_to_student(_nested(rows), data, layout)
    for i, ((prompt, response, teacher_response, skip), logprobs, ids) in enumerate(
        zip(SAMPLES, out["teacher_logprobs"].unbind(), out["teacher_ids"].unbind(), strict=True)
    ):
        p, r, t, body = len(prompt), len(response), len(teacher_response), len(response) - skip
        expected_lp = torch.zeros(p + r)
        expected_ids = torch.zeros(p + r, dtype=torch.int32)
        for j in range(body):
            # Row r scores token r + 1: the student's body token skip + j is scored by the teacher row
            # that predicts its own copy of that token, at the end of the teacher response.
            expected_lp[p - 1 + skip + j] = -(1000.0 * i + p - 1 + t - body + j)
            expected_ids[p - 1 + skip + j] = response[skip + j]
        assert logprobs.shape == ids.shape == (p + r, 1)
        assert logprobs.dtype == torch.float32 and ids.dtype == torch.int32
        assert torch.equal(logprobs[:, 0], expected_lp)
        assert torch.equal(ids[:, 0], expected_ids)


def test_teacher_rows_reject_wrong_length():
    data = _student_batch(SAMPLES[:1])
    _, layout = build_teacher_batch(data)
    with pytest.raises(ValueError, match="log-probs"):
        teacher_rows_to_student(_nested([torch.zeros(3)]), data, layout)


def _distillation(**overrides):
    config = OmegaConf.load("verl/trainer/config/distillation/distillation.yaml")
    config.pop("defaults", None)
    config.enabled = True
    config.distillation_loss.loss_mode = "k1"
    config.distillation_loss.topk = None
    config.distillation_loss.use_policy_gradient = True
    config.teacher_models.teacher_model.model_path = "/models/teacher"
    config.teacher_placement = "colocated"
    config.n_gpus_per_node = 0
    config.nnodes = 0
    for key, value in overrides.items():
        OmegaConf.update(config, key, value)
    return omega_conf_to_dataclass(config)


def test_colocated_config_needs_no_teacher_pool():
    config = _distillation()
    assert config.teacher_placement == "colocated" and is_colocated_teacher(config)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"n_gpus_per_node": 1, "nnodes": 1}, "n_gpus_per_node"),
        ({"teacher_models.teacher_model.model_path": None}, "model_path"),
        ({"teacher_placement": "remote"}, "teacher_placement"),
    ],
)
def test_colocated_config_validation(overrides, match):
    # Hydra instantiation wraps the dataclass ValueError.
    with pytest.raises(Exception, match=match):
        _distillation(**overrides)


def test_colocated_config_rejects_topk_losses():
    with pytest.raises(Exception, match="sampled tokens"):
        _distillation(**{"distillation_loss.loss_mode": "forward_kl_topk", "distillation_loss.topk": 8})


def test_padding_template_resets_teacher_fields():
    source = {
        "prompts": torch.tensor([1, 2, 3]),
        "responses": torch.tensor([4, 5]),
        "input_ids": torch.tensor([1, 2, 3, 4, 5]),
        "position_ids": torch.arange(5),
        "response_mask": torch.ones(2, dtype=torch.int64),
        "teacher_responses": torch.tensor([7, 8, 5]),
        "teacher_response_skip": torch.tensor(1),
    }
    sample, _ = construct_minimal_padding_template(source, {}, eos_token_id=9)
    assert sample["teacher_responses"].tolist() == sample["responses"].tolist() == [9]
    assert sample["teacher_response_skip"].item() == 0


def _budget_rank(rank, world_size, port, layouts, results):
    import torch.distributed as dist

    from verl.workers.engine_workers import teacher_token_budget

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        results[rank] = teacher_token_budget(layouts[rank], budget=10)
    finally:
        dist.destroy_process_group()


def test_teacher_token_budget_is_identical_across_dp_ranks():
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # rank 0 fits the budget; rank 1 has a 13-token teacher sequence (native header).
    layouts = [[(4, 3, 4, 2)], [(5, 6, 8, 3)]]
    results = mp.Manager().dict()
    mp.spawn(_budget_rank, args=(2, port, layouts, results), nprocs=2, join=True)
    assert dict(results) == {0: 13, 1: 13}


def test_teacher_token_budget_keeps_configured_budget_without_dist():
    from verl.workers.engine_workers import teacher_token_budget

    assert teacher_token_budget([(4, 3, 4, 2)], budget=10) == 10
    assert teacher_token_budget([(5, 6, 8, 3)], budget=10) == 13
