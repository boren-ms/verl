"""The opt-in smoke recorder excludes padding and leaves the objective unchanged."""

import json

import torch

from verl.trainer.ppo.gspo_diagnostics import dump_gspo_diagnostics


def test_diagnostics_disabled_does_not_create_files(tmp_path, monkeypatch):
    monkeypatch.delenv("VERL_GSPO_DIAGNOSTICS_DIR", raising=False)
    dump_gspo_diagnostics(None, None, None, None, None)
    assert not list(tmp_path.iterdir())


def test_diagnostics_records_sequences_and_only_kept_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("VERL_GSPO_DIAGNOSTICS_DIR", str(tmp_path))
    ratios = torch.tensor([1.001, 0.999, 1.0], requires_grad=True)
    advantages = torch.tensor([[2.0, 2.0, 99.0], [-1.0, -1.0, 99.0], [1.0, 1.0, 1.0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    weights = torch.tensor([[0.5, 1.5, 99.0], [0.0, 5.0, 99.0], [99.0, 99.0, 99.0]])
    dump_gspo_diagnostics(ratios.log(), advantages, mask, 0.0003, 0.0004, weights)
    record = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert len(record["sequences"]) == 2
    first, second = record["sequences"]
    assert first["objective_clipped_token_fraction"] == second["objective_clipped_token_fraction"] == 1.0
    assert first["advantage_mean"] == 2.0
    assert first["tis"]["count"] == 2 and first["tis"]["sum"] == 2.0
    assert second["tis"]["zero_count"] == 1 and second["tis"]["max"] == 5.0
    assert sum(second["tis"]["histogram_counts"]) == 2
    assert ratios.grad is None


def test_recorder_preserves_gspo_loss_and_gradient(tmp_path, monkeypatch):
    from verl.trainer.ppo.core_algos import compute_policy_loss_gspo
    from verl.workers.config.actor import ActorConfig

    config = ActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        loss_agg_mode="seq-mean-token-mean",
    )
    old = torch.tensor([[-1.0, -0.5], [-2.0, -1.0]])
    advantages = torch.tensor([[0.003, 0.003], [-0.002, -0.002]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    gradients, losses = [], []
    for enabled in (False, True):
        if enabled:
            monkeypatch.setenv("VERL_GSPO_DIAGNOSTICS_DIR", str(tmp_path))
        else:
            monkeypatch.delenv("VERL_GSPO_DIAGNOSTICS_DIR", raising=False)
        current = (old + 1e-4).detach().requires_grad_()
        loss, _ = compute_policy_loss_gspo(old, current, advantages, mask, config=config)
        loss.backward()
        gradients.append(current.grad.clone())
        losses.append(loss.detach())
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
