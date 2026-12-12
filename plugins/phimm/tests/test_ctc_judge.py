"""Check reward semantics and actual CTC loss/cache behavior without a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from recipe.phimm.agentic.ctc_calibration import calibrate_kappa, run_calibration
from recipe.phimm.agentic.ctc_judge import FrozenCTCJudge, add_acoustic_reward, judge_enabled, select_node_judge
from recipe.phimm.agentic.scoring import ctc_monitor_metrics


def calibration_records(parents=2, samples=1):
    return [
        {
            "session": f"p{parent}_{sample}",
            "wer_delta": (parent % 3 - 1) * 0.1,
            "ctc_delta": parent % 3 - 1,
            "ctc_score": -2.0 + parent % 3 - 1,
            "greedy_ctc_score": -2.0,
            "ctc_clipped": 0,
            "greedy_ctc_clipped": 0,
            "ctc_impossible_segments": 0,
        }
        for parent in range(parents)
        for sample in range(samples)
    ]


def calibrate(records):
    return calibrate_kappa(records, expected_sessions={r["session"] for r in records})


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


def test_remax_subtracts_raw_greedy_baseline_after_sample_acoustic_delta():
    greedy = add_acoustic_reward({"score": 0.7}, -2.0, mu=0.6, kappa=0.2, wer_delta_scale=0.3)
    greedy.update(ctc_clipped=1, ctc_clipped_segments=2, ctc_impossible_segments=1)
    sample = add_acoustic_reward({"score": 0.8}, -1.0, mu=0.6, kappa=0.2, wer_delta_scale=0.3, greedy=greedy)
    assert sample["score"] - greedy["score"] == pytest.approx((0.8 - 0.7) + 0.6 * 0.2 * (-1 - -2))
    assert sample["wer_reward"] == 0.8
    assert sample["greedy_wer_reward"] == 0.7
    assert sample["ctc_reward"] == 0.12
    assert sample["greedy_ctc_reward"] == 0
    assert greedy["score"] == 0.7
    assert sample["ctc_scaled_delta"] == 0.2
    assert sample["d_score"] == sample["score"] - greedy["score"]
    assert sample["greedy_ctc_clipped"] == 1
    assert sample["greedy_ctc_clipped_segments"] == 2
    assert sample["greedy_ctc_impossible_segments"] == 1


@pytest.mark.parametrize(
    "scaled_delta,expected,clipped", [(-0.7, -0.6, 1), (-0.6, -0.6, 0), (0.6, 0.6, 0), (0.7, 0.6, 1)]
)
def test_acoustic_delta_clips_before_mu_at_both_boundaries(scaled_delta, expected, clipped):
    greedy = add_acoustic_reward({"score": 0.7}, -5.0, mu=0.6, kappa=1, wer_delta_scale=0.3)
    sample = add_acoustic_reward({"score": 0.8}, -5 + scaled_delta, mu=0.6, kappa=1, wer_delta_scale=0.3, greedy=greedy)
    assert greedy["score"] == 0.7
    assert sample["ctc_scaled_delta"] == pytest.approx(scaled_delta)
    assert sample["ctc_reward"] == pytest.approx(0.6 * expected)
    assert sample["score"] - greedy["score"] == pytest.approx(0.1 + 0.6 * expected)
    assert sample["ctc_delta_clipped"] == clipped


def test_calibration_collects_raw_deltas_without_provisional_reward_scales():
    greedy = add_acoustic_reward({"score": 0.7}, -2.0, mu=0.6, kappa=None, calibration_only=True)
    sample = add_acoustic_reward({"score": 0.8}, -1.0, mu=0.6, kappa=None, calibration_only=True, greedy=greedy)
    assert greedy["score"] == 0.7
    assert sample["score"] == 0.8
    assert sample["ctc_reward"] == 0
    assert sample["ctc_delta"] == 1
    assert sample["wer_delta"] == pytest.approx(0.1)


@pytest.mark.parametrize("scale", [None, 0, float("nan")])
def test_production_requires_fixed_positive_wer_delta_scale(scale):
    with pytest.raises(ValueError, match="WER-delta scale"):
        add_acoustic_reward({"score": 0.7}, -2.0, mu=0.6, kappa=0.2, wer_delta_scale=scale)


def test_language_routing_completely_skips_aishell():
    config = {"asr": {"ctc_judge": {"enabled": True, "mu": 0.6, "sources": ["noisy_ls"]}}}
    assert judge_enabled(config, {"data_source": "noisy_ls"})
    assert not judge_enabled(config, {"data_source": "aishell1_train_top10k"})


def test_calibration_uses_scaled_mad_and_reports_std_comparison():
    result = calibrate(calibration_records())
    assert result["kappa"] == pytest.approx(0.1)
    assert result["accepted"]
    constant = calibrate([{**r, "wer_delta": 0.1, "ctc_delta": 1} for r in calibration_records()])
    assert not constant["accepted"]
    assert constant["kappa"] is None
    records = calibration_records(4)
    for record, wer, ctc in zip(records, [-0.1, 0, 0.1, 10], [-1, 0, 1, 1], strict=True):
        record.update(wer_delta=wer, ctc_delta=ctc)
    robust = calibrate(records)
    assert robust["kappa"] == pytest.approx(0.2)
    assert robust["wer_delta_scale"] == pytest.approx(0.14826)
    assert robust["kappa_std"] > 5


def test_calibration_keeps_all_992_but_excludes_both_sides_of_clipped_pairs():
    records = calibration_records(124, 8)
    records[0].update(ctc_clipped=1, ctc_score=-50, ctc_delta=-48, wer_delta=-9, ctc_impossible_segments=1)
    for record in records[8:16]:
        record.update(greedy_ctc_clipped=1, greedy_ctc_score=-50, ctc_delta=48, wer_delta=9)
    result = calibrate(records)
    assert result["accepted"]
    assert result["n"] == 992
    assert result["std_n"] == 983
    assert result["sample_clipped_count"] == 1
    assert result["sample_clipped_fraction"] == 1 / 992
    assert result["greedy_clipped_count"] == 1
    assert result["greedy_count"] == 124
    assert result["greedy_clipped_fraction"] == 1 / 124
    assert result["kappa"] == pytest.approx(0.1)
    assert result["dispersion_all"]["ctc_delta_std"] > result["ctc_delta_std"]
    assert result["dispersion_all"]["ctc_delta_scaled_mad"] > 0
    assert result["sample_score_quantiles"]["0"] == -50
    assert result["greedy_score_quantiles"]["0"] == -50


@pytest.mark.parametrize("side", ["sample", "greedy"])
def test_score_clipping_above_promoted_main_arm_limits_rejects_kappa(side):
    records = calibration_records(124, 8)
    if side == "sample":
        for record in records[:30]:
            record.update(ctc_clipped=1, ctc_score=-50)
    else:
        for record in records[:24]:
            record.update(greedy_ctc_clipped=1, greedy_ctc_score=-50)
    result = calibrate(records)
    assert not result["accepted"]
    assert result["kappa"] is None
    assert result[f"{side}_clipped_fraction"] > (0.03 if side == "sample" else 0.02)


def test_missing_or_duplicate_trajectories_cannot_silently_change_calibration():
    records = calibration_records(124, 8)
    expected = {r["session"] for r in records}
    for bad in (records[:-5], records[:-1] + [records[0]]):
        with pytest.raises(ValueError, match="Incomplete CTC calibration"):
            calibrate_kappa(bad, expected_sessions=expected)


def test_inconsistent_greedy_baseline_is_rejected():
    records = calibration_records(2, 8)
    records[0]["greedy_ctc_score"] = -3
    with pytest.raises(ValueError, match="Inconsistent greedy"):
        calibrate(records)


def test_fully_clipped_batch_still_reports_clipping_and_quantiles():
    records = [{**r, "ctc_clipped": 1, "ctc_score": -50} for r in calibration_records()]
    result = calibrate(records)
    assert not result["accepted"]
    assert result["kappa"] is None
    assert result["sample_clipped_fraction"] == 1
    assert result["std_n"] == 0
    assert result["sample_score_quantiles"]["0.5"] == -50


@pytest.mark.parametrize("count", [100, 101, 351])
def test_acoustic_delta_clipping_is_monitor_only_in_promoted_main_arm(count):
    records = calibration_records(125, 8)
    for record in records[:count]:
        record.update(ctc_delta=-20, ctc_score=-22)
    result = calibrate(records)
    assert result["acoustic_delta_clipped_count"] == count
    assert result["acoustic_delta_clipped_fraction"] == count / 1000
    assert result["accepted"]
    assert result["kappa"] is not None
    assert result["acoustic_delta_monitor_exceeded"] is (count > 350)


def test_monitor_reports_sign_zero_cases_and_component_population_variance():
    records = [
        {
            "score": 1,
            "wer_reward": 1,
            "ctc_reward": -0.1,
            "ctc_delta": -2,
            "wer_delta": -0.2,
            "ctc_delta_clipped": 1,
            "ctc_clipped": 1,
        },
        {"score": 2, "wer_reward": 2, "ctc_reward": -0.1, "ctc_delta": -2, "wer_delta": 0, "ctc_delta_clipped": 1},
        {"score": 3, "wer_reward": 3, "ctc_reward": 0.1, "ctc_delta": 2, "wer_delta": -0.1, "ctc_delta_clipped": 1},
        {"score": 0},  # AISHELL contributes raw WER and zero acoustic reward.
    ]
    metrics = ctc_monitor_metrics(records)
    assert metrics["ctc-monitor/sample_count"] == 4
    assert metrics["ctc-monitor/english_sample_count"] == 3
    assert metrics["ctc-monitor/delta_clip_reward_sign_agreement"] == pytest.approx(1 / 3)
    assert metrics["ctc-monitor/delta_clip_wer_zero_fraction"] == pytest.approx(1 / 3)
    assert metrics["ctc-monitor/score_clip_reward_sign_agreement"] == 1
    assert metrics["ctc-monitor/wer_reward/mean"] == 1.5
    assert metrics["ctc-monitor/wer_reward/variance"] == 1.25
    assert metrics["ctc-monitor/acoustic_reward/mean"] == pytest.approx(-0.025)
    assert metrics["ctc-monitor/acoustic_reward/variance"] == pytest.approx(0.006875)
    assert ctc_monitor_metrics([{"score": 1}]) == {}


def test_offline_calibration_deduplicates_segments_skips_chinese_and_never_updates(monkeypatch, tmp_path):
    import json
    import sys

    batch = SimpleNamespace(keys=["p0_0_0", "p0_0_1", "p1_0_0", "zh_0_0"], partition_id="train")
    records = calibration_records()
    records = [records[0], records[0], records[1], {"score": 1.0}]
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
            asr=SimpleNamespace(
                ctc_judge=SimpleNamespace(
                    sources=["en"],
                    calibration_expected_samples=2,
                    score_floor=-50,
                    max_sample_clip_fraction=0.03,
                    max_greedy_clip_fraction=0.02,
                    acoustic_delta_monitor_fraction=0.35,
                )
            ),
            actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=1)),
        ),
        _next_train_batch=Mock(),
        _submit_batch_to_rollout=Mock(),
        replay_buffer=SimpleNamespace(sample=Mock(return_value=(batch, {}))),
        _shutdown_dump_executor=Mock(),
        _update_actor=Mock(),
    )
    from tensordict import NonTensorStack, TensorDict

    prompts = TensorDict(
        uid=NonTensorStack.from_list(["p0", "p1", "zh"]),
        data_source=NonTensorStack.from_list(["en", "en", "zh"]),
        batch_size=[3],
    )
    trainer._next_train_batch.return_value = prompts
    result = run_calibration(trainer, "manager")
    assert result["n"] == 2
    assert result["kappa"] == pytest.approx(0.1)
    assert json.loads((tmp_path / "ctc_calibration.json").read_text())["step"] == 0
    assert len((tmp_path / "ctc_calibration_rows.jsonl").read_text().splitlines()) == 2
    trainer._update_actor.assert_not_called()
    assert trainer.global_steps == 0
    # A missing trajectory leaves durable evidence but cannot produce kappa.
    batch.keys = ["p0_0_0", "p0_0_1", "zh_0_0"]
    monkeypatch.setitem(
        sys.modules,
        "transfer_queue",
        SimpleNamespace(
            kv_batch_get=lambda **kw: {"extra_fields": [{"reward_extra_info": r} for r in records[:2] + records[3:]]}
        ),
    )
    with pytest.raises(ValueError, match="CTC calibration rejected"):
        run_calibration(trainer, "manager")
    rejected = json.loads((tmp_path / "ctc_calibration.json").read_text())
    assert rejected["kappa"] is None
    assert not rejected["accepted"]
    assert "Incomplete" in rejected["error"]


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
    judge.score_floor = -50.0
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


@pytest.mark.parametrize("tokens,frame_count", [([1], 4), ([1, 1], 2)])
def test_nonfinite_logits_are_errors_even_for_impossible_targets(monkeypatch, tokens, frame_count):
    import json

    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    logp = torch.full((frame_count, 1, 3), 1 / 3).log()
    logp.fill_(float("nan"))
    judge = FrozenCTCJudge.__new__(FrozenCTCJudge)
    judge.parents = {"parent": [(logp, frame_count * 0.02, False)]}
    judge.version = 2609
    judge.score_floor = -50.0
    judge.model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    judge.processor = SimpleNamespace(tokenizer=Mock(return_value=SimpleNamespace(input_ids=tokens)))
    with pytest.raises(ValueError, match="CTC_NONFINITE_DIAGNOSTIC=") as caught:
        judge.score("parent", [{}], ["hypothesis"])
    diagnostic = json.loads(str(caught.value).split("=", 1)[1])
    assert diagnostic["ctc_frames"] == frame_count
    assert diagnostic["target_tokens"] == len(tokens)
    minimum = len(tokens) + int(tokens == [1, 1])
    assert diagnostic["min_required_frames"] == minimum
    assert diagnostic["impossible_alignment"] == (minimum > frame_count)
    assert not diagnostic["logits_finite"]
    assert not diagnostic["log_probs_finite"]


@pytest.mark.parametrize("tokens,frame_count", [([1, 2, 1], 2), ([1, 1], 2), ([1, 2, 1, 2, 1, 2], 12)])
def test_clipping_retains_impossible_and_low_probability_targets(monkeypatch, tokens, frame_count):
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2048))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    judge = FrozenCTCJudge.__new__(FrozenCTCJudge)
    judge.version, judge.score_floor = 2609, -50.0
    judge.model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    judge.processor = SimpleNamespace(tokenizer=Mock(return_value=SimpleNamespace(input_ids=tokens)))
    logits = torch.full((frame_count, 1, 3), -1000.0)
    logits[:, :, 0] = 0
    judge.parents = {"parent": [(logits.log_softmax(-1), 1.0, True)]}
    result = judge.score("parent", [{}], ["hypothesis"])
    assert result["ctc_score"] == -50.0
    assert result["ctc_clipped"] == 1
    assert result["ctc_clipped_segments"] == 1
    assert result["ctc_impossible_segments"] == int(frame_count == 2)
    # Clip before duration weighting, and keep the flag even if the parent's
    # weighted score is above the floor (so calibration still excludes it).
    good = torch.full((20, 1, 3), 1 / 3).log()
    judge.parents["mixed"] = [(logits.log_softmax(-1), 1.0, True), (good, 3.0, True)]
    loss = torch.nn.functional.ctc_loss(good, tensor(tokens), tensor([20]), tensor([len(tokens)]), reduction="sum")
    expected_good = -float(loss) / max(len(tokens), 5)
    mixed = judge.score("mixed", [{}, {}], ["hypothesis", "hypothesis"])
    assert mixed["ctc_score"] == pytest.approx((-50 + 3 * expected_good) / 4)
    assert mixed["ctc_score"] > -50
    assert mixed["ctc_clipped"] == 1


def test_ctc_target_length_normalization_above_five_is_preserved(monkeypatch):
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2048))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    tokens = [1, 2, 1, 2, 1, 2, 1]
    logp = torch.full((20, 1, 3), 1 / 3).log()
    judge = FrozenCTCJudge.__new__(FrozenCTCJudge)
    judge.version, judge.score_floor = 2609, -50.0
    judge.model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    judge.processor = SimpleNamespace(tokenizer=Mock(return_value=SimpleNamespace(input_ids=tokens)))
    judge.parents = {"parent": [(logp, 1.0, True)]}
    loss = torch.nn.functional.ctc_loss(logp, tensor(tokens), tensor([20]), tensor([len(tokens)]), reduction="sum")
    result = judge.score("parent", [{}], ["hypothesis"])
    assert result["ctc_score"] == pytest.approx(-float(loss) / 7)
    assert result["ctc_clipped"] == 0
    # Feasible alignments with numerical failure remain errors, never floors.
    monkeypatch.setattr(torch.nn.functional, "ctc_loss", lambda *a, **kw: tensor(float("inf")))
    with pytest.raises(ValueError, match="CTC_NONFINITE_DIAGNOSTIC="):
        judge.score("parent", [{}], ["hypothesis"])
