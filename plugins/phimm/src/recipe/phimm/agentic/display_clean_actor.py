# Copyright 2026 Bo Ren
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
"""只读 actor 探针；不修改标准 GSPO loss 或 optimizer 调度。"""

from functools import partial

import torch

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding


def injected_ratio_stats(log_probs, old_log_probs, mask, flags, clip_low, clip_high):
    """与 GSPO 一致的 masked mean log-ratio（上限 exp(10)）。"""
    active = mask.bool()
    valid = flags.bool() & active.any(-1)
    ratios = (
        (((log_probs.detach() - old_log_probs) * active).sum(-1) / active.sum(-1).clamp(min=1))
        .clamp(max=10)
        .exp()[valid]
    )
    return ratios.sum(), ((ratios < 1 - clip_low) | (ratios > 1 + clip_high)).sum(), valid.sum()


def clean_probe_loss(config, model_output, data, dp_group=None, *, chunks):
    # Call the original loss unchanged; diagnostics are detached from autograd.
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    flags = torch.tensor(
        [bool(extra.get("is_injected_clean", False)) for extra in list(data["extra_fields"])],
        device=model_output["log_probs"].device,
    )
    padded = data.select("old_log_probs", "response_mask").to_padded_tensor()
    stats = injected_ratio_stats(
        no_padding_2_padding(model_output["log_probs"], data),
        padded["old_log_probs"],
        padded["response_mask"],
        flags,
        config.clip_ratio_low if config.clip_ratio_low is not None else config.clip_ratio,
        config.clip_ratio_high if config.clip_ratio_high is not None else config.clip_ratio,
    )
    chunks.append(torch.stack([value.float() for value in stats]).detach())
    return loss, metrics


class CleanProbeTrainingWorker(TrainingWorker):
    def train_batch(self, data):
        output = super().train_batch(data)
        self.clean_optimizer_updates += 1
        return output


class CleanProbeActorRolloutRefWorker(ActorRolloutRefWorker):
    actor_worker_cls = CleanProbeTrainingWorker

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        self.clean_chunks = []
        self.loss_fn = partial(clean_probe_loss, config=self.loss_fn.keywords["config"], chunks=self.clean_chunks)
        self.actor.set_loss_fn(self.loss_fn)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        self.clean_chunks.clear()
        self.actor.clean_optimizer_updates = 0
        try:
            output = super().update_actor(data)
            if not self.clean_chunks:
                raise RuntimeError("display clean probe did not observe an actor forward")
            stats = torch.stack(self.clean_chunks).sum(0)
            torch.distributed.all_reduce(stats, group=self.actor.engine.get_data_parallel_group())
            if output is not None:
                count = stats[2].item()
                tu.get(output, "metrics").update(
                    {
                        "display_clean/seq_ratio": [stats[0].item() / count if count else 0.0],
                        "display_clean/clip_frac": [stats[1].item() / count if count else 0.0],
                        "display_clean/optimizer_updates": [self.actor.clean_optimizer_updates],
                    }
                )
            return output
        finally:
            self.clean_chunks.clear()
