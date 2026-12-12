"""Check reward semantics and actual CTC loss/cache behavior without a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from recipe.phimm.agentic.ctc_calibration import calibrate_kappa, run_calibration
from recipe.phimm.agentic.ctc_judge import FrozenCTCJudge, add_acoustic_reward, judge_enabled, select_node_judge


def test_cpu_only_helper_routes_to_existing_gpu_judge():
    actors = {"gpu-b": object(), "gpu-a": object()}
    assert select_node_judge(actors, "gpu-b") is actors["gpu-b"]
    assert select_node_judge(actors, "cpu-head") is actors["gpu-a"]
    with pytest.raises(ValueError, match="No GPU-node"):
        select_node_judge({}, "cpu-head")


def test_zero_mu_returns_identical_reward_object():
    baseline = {"score": -0.123456789, "d_score": 0.0123456789, "word": 0.75}
    assert add_acoustic_reward(baseline, float("nan"), mu=0, kappa=None) is baseline
    assert not judge_enabled({"asr": {"ctc_judge": {"enabled": True, "mu": 0}}})


def test_remax_subtracts_acoustic_baseline_exactly_once():
    greedy = add_acoustic_reward({"score": 0.7}, -2.0, mu=0.6, kappa=0.2)
    sample = add_acoustic_reward({"score": 0.8}, -1.0, mu=0.6, kappa=0.2, greedy=greedy)
    assert sample["score"] - greedy["score"] == pytest.approx((0.8 - 0.7) + 0.6 * 0.2 * (-1 - -2))
    assert sample["wer_reward"] == 0.8
    assert sample["greedy_wer_reward"] == 0.7
    assert sample["ctc_reward"] == -0.12
    assert sample["greedy_ctc_reward"] == -0.24
    assert sample["d_score"] == sample["score"] - greedy["score"]


def test_language_routing_completely_skips_aishell():
    config = {"asr": {"ctc_judge": {"enabled": True, "mu": 0.6, "sources": ["noisy_ls"]}}}
    assert judge_enabled(config, {"data_source": "noisy_ls"})
    assert not judge_enabled(config, {"data_source": "aishell1_train_top10k"})


def test_calibration_uses_population_std_of_differences():
    result = calibrate_kappa([{"wer_delta": -0.1, "ctc_delta": -1}, {"wer_delta": 0.1, "ctc_delta": 1}])
    assert result["kappa"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="zero-variance"):
        calibrate_kappa([{"wer_delta": 0.1, "ctc_delta": 1}] * 2)


def test_offline_calibration_deduplicates_segments_skips_chinese_and_never_updates(monkeypatch, tmp_path):
    import json
    import sys

    batch = SimpleNamespace(keys=["p_0_0", "p_0_1", "p_1_0", "zh_0_0"], partition_id="train")
    records = [
        {"wer_delta": -0.1, "ctc_delta": -1},
        {"wer_delta": -0.1, "ctc_delta": -1},
        {"wer_delta": 0.1, "ctc_delta": 1},
        {"score": 1.0},
    ]
    monkeypatch.setitem(
        sys.modules,
        "transfer_queue",
        SimpleNamespace(kv_batch_get=lambda **kw: {"extra_fields": [{"reward_extra_info": r} for r in records]}),
    )
    trainer = SimpleNamespace(
        global_steps=0,
        config=SimpleNamespace(
            trainer=SimpleNamespace(resume_mode="disable", default_local_dir=str(tmp_path)),
            data=SimpleNamespace(train_batch_size=3),
        ),
        _next_train_batch=Mock(return_value="first batch"),
        _submit_batch_to_rollout=Mock(),
        replay_buffer=SimpleNamespace(sample=Mock(return_value=(batch, {}))),
        _shutdown_dump_executor=Mock(),
        _update_actor=Mock(),
    )
    result = run_calibration(trainer, "manager")
    assert result["n"] == 2
    assert result["kappa"] == pytest.approx(0.1)
    assert json.loads((tmp_path / "ctc_calibration.json").read_text())["step"] == 0
    assert len((tmp_path / "ctc_calibration_rows.jsonl").read_text().splitlines()) == 2
    trainer._update_actor.assert_not_called()
    assert trainer.global_steps == 0


def test_audio_forward_cached_for_all_nine_candidates_and_duration_weighted(monkeypatch):
    # Execute production cache, target normalization and CTC loss on CPU.
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2048))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    judge = FrozenCTCJudge.__new__(FrozenCTCJudge)
    judge.parents, judge.version = {}, 2609
    judge.model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    tokenizer = Mock(return_value=SimpleNamespace(input_ids=[1]))
    judge.processor = SimpleNamespace(tokenizer=tokenizer)
    a = tensor([[[0.1, 0.9]], [[0.8, 0.2]]]).log()
    b = tensor([[[0.7, 0.3]], [[0.9, 0.1]]]).log()
    judge._encode = Mock(return_value=[(a, 1.0, True), (b, 3.0, True)])
    expected = []
    for frame in (a, b):
        loss = torch.nn.functional.ctc_loss(frame, tensor([1]), tensor([2]), tensor([1]), reduction="sum")
        expected.append(-float(loss) / 5)
    for _ in range(9):
        result = judge.score("parent1", [{}, {}], ["a", "a"])
        assert result["ctc_score"] == pytest.approx((expected[0] + 3 * expected[1]) / 4)
    judge._encode.assert_called_once()
    assert result["ctc_forward_cache_hit"] == 1
    tokenizer.assert_called_with("A", add_special_tokens=False)
    judge.release("parent1")
    assert judge.parents == {}


@pytest.mark.parametrize(
    "tokens,frame_count,finite,minimum", [([1, 2, 1], 2, True, 3), ([1, 1], 2, True, 3), ([1], 4, False, 1)]
)
def test_nonfinite_diagnostic_distinguishes_alignment_from_numerics(monkeypatch, tokens, frame_count, finite, minimum):
    import json

    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    logp = torch.full((frame_count, 1, 3), 1 / 3).log()
    if not finite:
        logp.fill_(float("nan"))
    judge = FrozenCTCJudge.__new__(FrozenCTCJudge)
    judge.parents = {"parent": [(logp, frame_count * 0.02, finite)]}
    judge.version = 2609
    judge.model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    judge.processor = SimpleNamespace(tokenizer=Mock(return_value=SimpleNamespace(input_ids=tokens)))
    with pytest.raises(ValueError, match="CTC_NONFINITE_DIAGNOSTIC=") as caught:
        judge.score("parent", [{}], ["hypothesis"])
    diagnostic = json.loads(str(caught.value).split("=", 1)[1])
    assert diagnostic["ctc_frames"] == frame_count
    assert diagnostic["target_tokens"] == len(tokens)
    assert diagnostic["min_required_frames"] == minimum
    assert diagnostic["adjacent_repeat_count"] == minimum - len(tokens)
    assert diagnostic["impossible_alignment"] == (minimum > frame_count)
    assert diagnostic["logits_finite"] is finite
    assert diagnostic["log_probs_finite"] is finite
