# Copyright 2026 Individual Contributor: Bo Ren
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

"""Honor an explicit CUDA runtime when TileLang also loads a cudart stub."""

import os
from functools import wraps


def configure_cuda_runtime():
    if not os.environ.get("VLLM_CUDART_SO_PATH"):
        return

    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    original = CudaRTLibrary.__init__
    if getattr(original, "_verl_explicit_cudart", False):
        return

    @wraps(original)
    def initialize(self, so_file=None):
        # vLLM 0.24 otherwise takes the first libcudart substring in /proc/maps,
        # which can be TileLang's incomplete libcudart_stub.so.
        return original(self, so_file=so_file or os.environ.get("VLLM_CUDART_SO_PATH"))

    initialize._verl_explicit_cudart = True
    CudaRTLibrary.__init__ = initialize
