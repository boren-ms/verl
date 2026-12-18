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
"""Auxiliary feature-consistency loss for the FSDP engine.

A submodule of the trained model (e.g. a speech encoder) is pulled towards a
frozen copy of itself evaluated on a *paired* input (e.g. the clean recording of
the noisy utterance the model is trained on)::

    loss = coef * agg(1 - cos(f_trained(x_train)_t, f_frozen(x_paired)_t))

The trained output is captured with a forward hook during the normal model
forward, so it carries the gradient of the real training graph. The frozen copy
is built once from the model's own checkpoint (``builder``), so it stays at the
initial weights even when training resumes from a later step. Frames are
aligned from the start; a frame counts only where both outputs are valid. The
per-utterance frame mean is aggregated like ``seq-mean-token-mean`` over the
global mini-batch, so ``coef`` is directly comparable with a token-mean CE.
Sequences without the submodule's input (e.g. text-only rows that pad the batch)
contribute zero, as they do to the CE.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, Optional

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss
from verl.utils.metric import AggregationType, Metric

__all__ = ["FeatureConsistency"]


def _load(path: str):
    module, _, name = path.partition(":")
    if not module or not name:
        raise ValueError(f"feature_consistency.builder must look like 'package.module:function', got {path!r}")
    return getattr(importlib.import_module(module), name)


def _split(output) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(features [B, T, D], valid [B, T] bool or None)`` from a submodule output."""
    if isinstance(output, torch.Tensor):
        return output, None
    if isinstance(output, tuple | list) and output and isinstance(output[0], torch.Tensor):
        mask = output[1] if len(output) > 1 else None
        if mask is not None:
            if not isinstance(mask, torch.Tensor):
                mask = None
            else:
                if mask.dim() == 3 and mask.shape[1] == 1:  # [B, 1, T] attention-style mask
                    mask = mask.squeeze(1)
                if mask.shape != output[0].shape[:2]:
                    raise ValueError(
                        f"feature mask shape {tuple(mask.shape)} does not match features {tuple(output[0].shape)}"
                    )
                mask = mask.bool()
        return output[0], mask
    raise TypeError(f"Cannot read features from submodule output of type {type(output).__name__}")


class FeatureConsistency:
    """Hook, frozen copy and loss for ``FSDPEngineConfig.feature_consistency``."""

    def __init__(self, options: Mapping[str, Any]):
        options = dict(options)
        unknown = set(options) - {"coef", "module", "builder", "inputs"}
        if unknown:
            raise ValueError(f"Unknown feature_consistency keys: {sorted(unknown)}")
        coef = options.get("coef")
        if isinstance(coef, bool) or not isinstance(coef, int | float) or not coef >= 0 or coef == float("inf"):
            raise ValueError(f"feature_consistency.coef must be a finite number >= 0, got {coef!r}")
        if not isinstance(options.get("module"), str) or not options["module"]:
            raise ValueError("feature_consistency.module must name a submodule")
        if not isinstance(options.get("builder"), str):
            raise ValueError("feature_consistency.builder must be an import path 'package.module:function'")
        inputs = list(options.get("inputs") or [])
        if not inputs or not all(isinstance(key, str) and key for key in inputs):
            raise ValueError("feature_consistency.inputs must list the multi_modal_inputs keys of the paired input")
        self.coef = float(coef)
        self.module_name = options["module"]
        self.builder = options["builder"]
        self.inputs = inputs
        self.frozen: Optional[torch.nn.Module] = None
        self.target: Optional[torch.nn.Module] = None

    def pop_inputs(self, model_inputs: dict) -> Optional[list]:
        """Remove the paired inputs from ``model_inputs``; None if the micro-batch has none."""
        values = [model_inputs.pop(key, None) for key in self.inputs]
        if all(value is None for value in values):
            return None
        missing = [key for key, value in zip(self.inputs, values, strict=True) if value is None]
        if missing:
            raise ValueError(f"feature_consistency: micro-batch lacks paired inputs {missing}")
        return values

    def find_target(self, model: torch.nn.Module) -> torch.nn.Module:
        if self.target is None:
            suffix = "." + self.module_name
            matches = [m for name, m in model.named_modules() if name == self.module_name or name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"feature_consistency.module {self.module_name!r} matches {len(matches)} submodules")
            self.target = matches[0]
        return self.target

    def build_frozen(self, local_path: str, device, dtype) -> torch.nn.Module:
        if self.frozen is None:
            frozen = _load(self.builder)(local_path, device, dtype)
            frozen.eval()
            frozen.requires_grad_(False)
            self.frozen = frozen
        return self.frozen

    def capture(self, model: torch.nn.Module):
        """Context manager collecting the target submodule's outputs of one forward pass."""
        target = self.find_target(model)
        outputs: list = []

        class _Capture:
            def __enter__(self_inner):
                self_inner.handle = target.register_forward_hook(lambda _m, _a, out: outputs.append(out))
                return outputs

            def __exit__(self_inner, *exc):
                # Removed before backward so activation-checkpoint recomputation does not re-capture.
                self_inner.handle.remove()
                return False

        return _Capture()

    def loss(
        self,
        captured: list,
        paired: list,
        *,
        num_sequences: int,
        dp_size: int,
        global_batch_size: Optional[int],
    ) -> tuple[torch.Tensor, dict]:
        if len(captured) != 1:
            raise RuntimeError(f"feature_consistency: {self.module_name!r} ran {len(captured)} times in one forward")
        trained, trained_valid = _split(captured[0])
        if not trained.requires_grad:
            raise RuntimeError(f"feature_consistency: {self.module_name!r} output has no gradient (frozen module?)")
        # Rows are the sequences that carry audio: padding rows added to balance the batch have empty
        # multi_modal_inputs, so neither the trained submodule nor the paired input sees them. They add
        # nothing to the sum, while the global denominator stays the CE's.
        paired_rows = paired[0].shape[0]
        if trained.shape[0] != paired_rows or paired_rows > num_sequences:
            raise ValueError(
                f"feature_consistency: {trained.shape[0]} feature rows, {paired_rows} paired rows, "
                f"{num_sequences} sequences (expected one paired input per sequence with audio)"
            )
        dtype = next(self.frozen.parameters()).dtype
        args = [
            value.to(device=trained.device, dtype=dtype) if value.is_floating_point() else value.to(trained.device)
            for value in paired
        ]
        with torch.no_grad():
            target, target_valid = _split(self.frozen(*args))
        if target.shape[0] != trained.shape[0] or target.shape[-1] != trained.shape[-1]:
            raise ValueError(
                f"feature_consistency: frozen output {tuple(target.shape)} vs trained {tuple(trained.shape)}"
            )
        length = min(trained.shape[1], target.shape[1])
        valid = torch.ones(trained.shape[0], length, dtype=torch.bool, device=trained.device)
        if trained_valid is not None:
            valid &= trained_valid[:, :length]
        if target_valid is not None:
            valid &= target_valid[:, :length].to(trained.device)
        distance = 1 - F.cosine_similarity(trained[:, :length].float(), target[:, :length].float(), dim=-1)
        loss = agg_loss(
            loss_mat=distance,
            loss_mask=valid.float(),
            loss_agg_mode="seq-mean-token-mean",
            dp_size=dp_size,
            global_batch_size=global_batch_size,
        )
        trained_frames = (
            trained_valid.sum(-1)
            if trained_valid is not None
            else torch.full_like(valid[:, 0], trained.shape[1], dtype=torch.long)
        )
        target_frames = (
            target_valid.sum(-1)
            if target_valid is not None
            else torch.full_like(valid[:, 0], target.shape[1], dtype=torch.long)
        )
        per_sequence = (distance * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        aggregation = AggregationType.SUM if (dp_size > 1 or global_batch_size is not None) else AggregationType.MEAN
        metrics = {
            "actor/feature_loss": Metric(value=loss.detach(), aggregation=aggregation),
            "actor/feature_cos_distance": Metric(value=per_sequence.mean().detach(), aggregation=AggregationType.MEAN),
            "actor/feature_length_mismatch": Metric(
                value=(trained_frames.to(target_frames.device) != target_frames).float().mean().detach(),
                aggregation=AggregationType.MEAN,
            ),
            "actor/feature_coef": self.coef,
        }
        return loss, metrics
