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
"""Opt-in transport port separation for single-GPU vLLM replicas.

This avoids sharing the kernel's ephemeral outgoing port range. It is an
avoidance measure, not an atomic reservation: upstream vLLM releases its
probe socket before TCPStore listens, and may scan beyond its starting port.
Use only on an exclusive, preflighted pool, and retain startup failure guards.
"""

import os
import socket
from contextlib import ExitStack
from pathlib import Path

PORT_BASE_ENV = "VERL_VLLM_REPLICA_PORT_BASE"
PORT_END_ENV = "VERL_VLLM_REPLICA_PORT_END"
PORT_STRIDE = 64
MAX_REPLICAS = 32
ROLE_OFFSETS = {"rollout": 0, "teacher": 1, "reward": 2}


def replica_port_env(
    replica_rank: int,
    *,
    world_size: int,
    nnodes: int,
    role: str = "rollout",
    name_suffix: str = "",
) -> dict[str, str]:
    """Return actor env overrides; do absolutely nothing unless opted in.

    Each role/global replica index owns a distinct 64-port candidate interval.
    Named extra replicas and non-single-GPU topologies are deliberately rejected
    rather than silently assigning overlapping ranges.
    """
    configured = os.environ.get(PORT_BASE_ENV)
    if configured is None:
        return {}
    base = int(configured)
    if world_size != 1 or nnodes != 1 or name_suffix:
        raise ValueError("Replica port separation supports only unnamed single-GPU, single-node replicas")
    if role not in ROLE_OFFSETS or not 0 <= replica_rank < MAX_REPLICAS:
        raise ValueError("Unsupported role or replica rank for vLLM port separation")
    if not 20000 <= base or base + len(ROLE_OFFSETS) * MAX_REPLICAS * PORT_STRIDE > 30000:
        raise ValueError("All vLLM replica candidate intervals must fit in 20000..29999")
    if "VLLM_PORT" in os.environ or PORT_END_ENV in os.environ:
        raise ValueError("Do not combine replica port separation with inherited per-actor port overrides")
    start = base + (ROLE_OFFSETS[role] * MAX_REPLICAS + replica_rank) * PORT_STRIDE
    return {"VLLM_PORT": str(start), PORT_END_ENV: str(start + PORT_STRIDE - 1)}


def preflight_replica_ports() -> None:
    """On the actual actor node, reject ephemeral or already occupied intervals.

    No listener remains after this function returns. The caller must not claim
    this check removes upstream vLLM's check-then-bind race with unrelated
    processes. In particular it must stop on startup failure, not retry training.
    """
    if PORT_BASE_ENV not in os.environ:
        return
    start = int(os.environ["VLLM_PORT"])
    end = int(os.environ[PORT_END_ENV])
    if not 20000 <= start <= end < 30000 or end - start + 1 != PORT_STRIDE:
        raise ValueError("Invalid vLLM replica port interval")
    ephemeral_start, ephemeral_end = map(int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
    if max(start, ephemeral_start) <= min(end, ephemeral_end):
        raise ValueError("vLLM replica port interval overlaps this node's ephemeral outgoing ports")
    with ExitStack() as stack:
        for port in range(start, end + 1):
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            sock.bind(("", port))
