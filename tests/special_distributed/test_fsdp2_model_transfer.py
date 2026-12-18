# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Regression test for FSDP2 full-parameter model offload/reload round trips.

The colocated actor moves its FSDP2 shards to CPU and back around the
old-log-prob and actor-update phases (``param_offload``). With uneven sharding
(a dim not divisible by the world size, e.g. 4096 over 7 ranks) the last rank
holds a short shard, and ``FSDPModule._apply`` pads it with a host-side
``copy_`` right after the device-to-host conversion. If that conversion were
non-blocking, the host copy could read the destination before the copy lands
and silently corrupt the shard. This test keeps the stream busy before every
offload, changes the weights between round trips (so stale host memory cannot
pass for the right values), and requires an exact round trip on every rank.

Launch (an odd world size exercises uneven shards on every rank count):
    torchrun --nproc-per-node=2 --standalone \
        tests/special_distributed/test_fsdp2_model_transfer.py
"""

import torch
import torch.distributed
from torch.distributed import init_device_mesh
from transformers import AutoModelForCausalLM, Qwen2Config

from verl.utils.device import get_device_name, get_torch_device
from verl.utils.distributed import initialize_global_process_group
from verl.utils.fsdp_utils import (
    MixedPrecisionPolicy,
    apply_fsdp2,
    load_fsdp2_model_to_gpu,
    offload_fsdp2_model_to_cpu,
)

ROUND_TRIPS = 5


def _local_tensor(tensor):
    return tensor._local_tensor if hasattr(tensor, "_local_tensor") else tensor


def _build_full_parameter_fsdp2_model(device_mesh):
    # 509 (vocab) and 257 (intermediate) are prime, so the embedding, lm_head and
    # MLP weights shard unevenly over any world size >= 2.
    config = Qwen2Config(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=257,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=509,
    )
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float32)
        model = model.to(device="cuda")

    fsdp_kwargs = {
        "mesh": device_mesh,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        ),
    }
    apply_fsdp2(model, fsdp_kwargs, {})
    assert all(param.requires_grad for param in model.parameters())
    return model


def main():
    if get_device_name() != "cuda":
        print("test_fsdp2_model_transfer skipped: the stream-delay check is CUDA-specific")
        return
    assert get_torch_device().device_count() >= 2, "need at least 2 GPUs for test"
    _, rank, world_size = initialize_global_process_group()
    device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("dp",))
    model = _build_full_parameter_fsdp2_model(device_mesh)
    uneven = sum(param.shape[0] % world_size != 0 for param in model.parameters() if param.dim() > 0)
    assert uneven > 0, "the test model must have unevenly sharded parameters"

    for round_trip in range(ROUND_TRIPS):
        with torch.no_grad():
            for param in model.parameters():
                _local_tensor(param).add_(1.0)
        expected_local_params = [_local_tensor(param).detach().clone() for param in model.parameters()]

        # Queue ~0.1 s of work so a non-blocking D2H copy would still be in flight
        # when FSDP pads the short shards on the host.
        torch.cuda._sleep(200_000_000)
        offload_fsdp2_model_to_cpu(model, empty_cache=False)
        for param in model.parameters():
            assert _local_tensor(param).device.type == "cpu"

        load_fsdp2_model_to_gpu(model)
        torch.cuda.synchronize()
        for param, expected in zip(model.parameters(), expected_local_params, strict=True):
            local_param = _local_tensor(param)
            assert local_param.device.type == "cuda"
            torch.testing.assert_close(
                local_param, expected, atol=0.0, rtol=0.0, msg=lambda m, i=round_trip: f"round trip {i}: {m}"
            )

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
    if rank == 0:
        print(f"test_fsdp2_model_transfer passed ({uneven} unevenly sharded params, {ROUND_TRIPS} round trips)")


if __name__ == "__main__":
    main()
