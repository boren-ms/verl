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
"""CPU-only transport tests; neither import torch/vLLM nor initialize a GPU."""

import ast
import importlib.util
import logging
import multiprocessing
import os
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

MODULE = (
    Path(os.environ["OPD_PORT_MODULE"])
    if "OPD_PORT_MODULE" in os.environ
    else Path(__file__).parents[2] / "verl/utils/vllm/replica_ports.py"
)
spec = importlib.util.spec_from_file_location("replica_ports", MODULE)
ports = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ports)


def configured_env(rank, **kwargs):
    return ports.replica_port_env(rank, world_size=kwargs.pop("world_size", 1), nnodes=1, **kwargs)


def stock_open_port():
    """Execute the installed, unmodified vLLM network functions without GPU imports."""
    spec = importlib.util.find_spec("vllm")
    source = Path(next(iter(spec.submodule_search_locations))) / "utils/network_utils.py"
    tree = ast.parse(source.read_text())
    functions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"get_open_port", "_get_open_port"}
    ]
    if len(functions) != 2:
        raise RuntimeError("Installed vLLM network utility does not match the reviewed 0.24.0 API")
    namespace = {
        "socket": socket,
        "os": os,
        "logger": logging.getLogger(__name__),
        "envs": SimpleNamespace(VLLM_PORT=int(os.environ["VLLM_PORT"])),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["get_open_port"]


def concurrent_replica(rank, barrier, queue):
    try:
        os.environ.clear()
        os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", OMP_NUM_THREADS="1")
        os.environ[ports.PORT_BASE_ENV] = "20000"
        env = configured_env(rank)
        os.environ.update(env)
        ports.preflight_replica_ports()
        get_open_port = stock_open_port()
        barrier.wait(timeout=30)
        listeners = []
        chosen = []
        try:
            for _ in range(4):
                candidate = get_open_port()
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("", candidate))
                sock.listen(1)
                listeners.append(sock)
                chosen.append(candidate)
            barrier.wait(timeout=30)
            queue.put((rank, chosen, None))
        finally:
            for sock in listeners:
                sock.close()
    except Exception as exc:
        queue.put((rank, [], repr(exc)))
        barrier.abort()


class ReplicaPortsTest(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void", "OMP_NUM_THREADS": "1"},
            clear=True,
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_unset_leaves_environment_and_unsupported_topology_unchanged(self):
        os.environ["VLLM_PORT"] = "32123"
        before = dict(os.environ)
        self.assertEqual(configured_env(999, world_size=8, name_suffix="extra"), {})
        with patch.object(ports.Path, "read_text", side_effect=AssertionError("disabled path must not read sysctl")):
            ports.preflight_replica_ports()
        self.assertEqual(dict(os.environ), before)

    def test_all_32_replicas_and_three_roles_have_disjoint_intervals(self):
        os.environ[ports.PORT_BASE_ENV] = "20000"
        intervals = []
        for role in ["rollout", "teacher", "reward"]:
            for rank in range(32):
                env = configured_env(rank, role=role)
                start, end = int(env["VLLM_PORT"]), int(env[ports.PORT_END_ENV])
                self.assertTrue(20000 <= start <= end < 30000)
                intervals.append(set(range(start, end + 1)))
        for i, current in enumerate(intervals):
            for other in intervals[i + 1 :]:
                self.assertTrue(current.isdisjoint(other))
        self.assertNotIn("VLLM_PORT", os.environ)  # Only actor overrides are returned.

    def test_invalid_base_fails_closed(self):
        for value in ["", "garbage", "19999", "23857", "30000"]:
            with self.subTest(value=value), patch.dict(os.environ, {ports.PORT_BASE_ENV: value}):
                with self.assertRaises(ValueError):
                    configured_env(0)

    def test_unsupported_topology_rank_role_or_suffix_fails_closed(self):
        os.environ[ports.PORT_BASE_ENV] = "20000"
        for rank, extra in [
            (-1, {}),
            (32, {}),
            (0, {"world_size": 8}),
            (0, {"role": "unknown"}),
            (0, {"name_suffix": "other"}),
        ]:
            with self.subTest(rank=rank, extra=extra), self.assertRaises(ValueError):
                configured_env(rank, **extra)
        with self.assertRaises(ValueError):
            ports.replica_port_env(0, world_size=1, nnodes=2)

    def test_inherited_port_override_fails_closed(self):
        os.environ[ports.PORT_BASE_ENV] = "20000"
        for key in ["VLLM_PORT", ports.PORT_END_ENV]:
            with patch.dict(os.environ, {key: "22222"}), self.assertRaises(ValueError):
                configured_env(0)

    def test_actual_node_ephemeral_overlap_fails_before_binding(self):
        os.environ[ports.PORT_BASE_ENV] = "20000"
        os.environ.update(configured_env(0))
        with patch.object(ports.Path, "read_text", return_value="20000 60999\n"):
            with patch.object(ports.socket, "socket", side_effect=AssertionError("must reject before binding")):
                with self.assertRaises(ValueError):
                    ports.preflight_replica_ports()

    def test_busy_interval_fails_and_closes_all_probe_sockets(self):
        os.environ[ports.PORT_BASE_ENV] = "20000"
        os.environ.update(configured_env(0))
        with socket.socket() as busy:
            busy.bind(("", 20003))
            with self.assertRaises(OSError):
                ports.preflight_replica_ports()
            with socket.socket() as reopened:
                reopened.bind(("", 20000))

    def test_eight_concurrent_replicas_stock_vllm_ports_are_disjoint(self):
        context = multiprocessing.get_context("fork")
        barrier, queue = context.Barrier(8), context.Queue()
        children = [context.Process(target=concurrent_replica, args=(rank, barrier, queue)) for rank in range(8)]
        for child in children:
            child.start()
        try:
            rows = [queue.get(timeout=60) for _ in children]
            self.assertTrue(all(error is None for _, _, error in rows), rows)
            chosen = [port for _, selected, _ in rows for port in selected]
            self.assertEqual(len(chosen), 32)
            self.assertEqual(len(set(chosen)), 32)
            for rank, selected, _ in rows:
                self.assertTrue(all(20000 + rank * 64 <= port < 20000 + (rank + 1) * 64 for port in selected))
            self.assertTrue(all(not 32768 <= port <= 60999 for port in chosen))
        finally:
            for child in children:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()
            for child in children:
                self.assertEqual(child.exitcode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
