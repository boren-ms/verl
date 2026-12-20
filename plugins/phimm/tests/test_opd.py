"""OPD teacher batch (option d), teacher log-probs on student tokens and the advantage."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from tensordict import NonTensorData, TensorDict

from recipe.phimm.agentic import opd


def _nested(rows, dtype=torch.int64):
    return torch.nested.as_nested_tensor([torch.tensor(r, dtype=dtype) for r in rows], layout=torch.jagged)


def test_teacher_scores_native_header_and_student_body():
    prompts, responses = [[1, 2, 3], [5], [4]], [[20, 21, 30, 31], [5], [40, 41]]
    header = {"opd_teacher_prefix": [7, 8, 9], "asr_format_len": 2}
    data = {
        "prompts": _nested(prompts),
        "responses": _nested(responses),
        # Sample 1 is padding (all masked, extra fields copied from a real sample); sample 2 has no header.
        "response_mask": _nested([[0, 0, 1, 1], [0], [1, 1]]),
        "position_ids": _nested([list(range(len(p) + len(r))) for p, r in zip(prompts, responses, strict=False)]),
        "multi_modal_inputs": torch.stack([NonTensorData({}) for _ in prompts]),
        "extra_fields": [header, header, {}],
        "temperature": NonTensorData(1.0),
    }
    teacher, skips = opd.build_teacher_batch(data)
    expected = [[1, 2, 3, 7, 8, 9, 30, 31], [5, 5], [4, 40, 41]]
    assert [t.tolist() for t in teacher["input_ids"].unbind()] == expected
    assert [t.tolist() for t in teacher["position_ids"].unbind()] == [list(range(len(e))) for e in expected]
    assert skips == [2, 0, 0] and teacher["temperature"] == 1.0
    # An engine whose log-prob row r is the id of token r + 1 (vLLM prompt_logprobs layout).
    log_probs = _nested([e[1:] + [0] for e in expected], dtype=torch.float32)
    out = opd.teacher_log_probs_for_student(log_probs, teacher, data, skips)
    assert [t.tolist() for t in out.unbind()] == [[0, 0, 30, 31], [5], [40, 41]]


class _Batch(SimpleNamespace):
    def __len__(self):
        return len(self.keys)


def test_advantage_is_clamped_teacher_student_log_ratio_on_body_tokens(monkeypatch):
    data = TensorDict(
        {
            "response_mask": _nested([[0, 1, 1], [1]]),
            "old_log_probs": _nested([[-1.0, -2.0, -30.0], [-0.5]], dtype=torch.float32),
            "teacher_log_probs": _nested([[0.0, -1.5, -1.0], [-1.0]], dtype=torch.float32),
        },
        batch_size=[2],
    )
    put = {}
    monkeypatch.setattr(opd.tq, "kv_batch_get", Mock(return_value=data))
    monkeypatch.setattr(opd.tq, "kv_batch_put", lambda keys, partition_id, fields: put.update(fields=fields))
    monkeypatch.setattr(opd, "KVBatchMeta", lambda **kwargs: SimpleNamespace(**kwargs))
    worker_group = Mock()
    batch = _Batch(keys=["a", "b"], tags=[{}, {}], partition_id="train", extra_info={"temperature": 0.7})
    opd.compute_advantage(worker_group, batch)
    request = worker_group.compute_teacher_log_prob.call_args.args[0]
    assert request.extra_info["temperature"] == 1.0 and batch.extra_info["temperature"] == 0.7
    advantages = [t.tolist() for t in put["fields"]["advantages"].unbind()]
    assert advantages == [[0.0, 0.5, 10.0], [-0.5]]


class _Tok:
    def decode(self, ids, **kwargs):
        return "".join(f"<{i}>" for i in ids)


def test_dump_lists_teacher_prefix_and_first_body_log_probs(monkeypatch):
    extra = {
        "opd_teacher_prefix": [7, 8],
        "asr_format_len": 1,
        "asr_previous_context": "Previous context: hi",
        "reward_extra_info": {"data_source": "earnings_sc23", "nested": [1]},
    }
    data = {
        "prompts": _nested([[1, 2], [3]]),
        "responses": _nested([[20, 30, 31], [5]]),
        "response_mask": _nested([[0, 1, 1], [0]]),
        "old_log_probs": _nested([[-1.0, -2.0, -3.0], [0.0]], dtype=torch.float32),
        "teacher_log_probs": _nested([[0.0, -0.5, -1.0], [0.0]], dtype=torch.float32),
        "advantages": _nested([[0.0, 1.5, 2.0], [0.0]], dtype=torch.float32),
        "extra_fields": [extra, extra],
    }
    written = {}
    monkeypatch.setattr(opd.tq, "kv_batch_get", Mock(return_value=data))
    monkeypatch.setattr(opd.bf, "write_bytes", lambda path, payload: written.update({path: payload}))
    batch = _Batch(keys=["a", "pad"], tags=[{}, {"is_padding": True}], partition_id="train")
    opd.dump_opd_batch(batch, _Tok(), "az://x/step_1.jsonl", first_tokens=1)
    (line,) = written["az://x/step_1.jsonl"].decode().splitlines()
    record = json.loads(line)
    assert record["data_source"] == "earnings_sc23" and "nested" not in record
    assert record["asr_previous_context"] == "Previous context: hi" and record["asr_format_len"] == 1
    assert record["student_header"] == "<20>" and record["teacher_prefix"] == "<7><8>"
    assert record["first_body_tokens"] == ["<30>"] and record["teacher_lp_first"] == [-0.5]
    assert record["old_lp_first"] == [-2.0] and record["adv_first"] == [1.5]
    assert record["body_len"] == 2 and record["last_body_token"] == "<31>" and record["adv_outside_body"] == 0
