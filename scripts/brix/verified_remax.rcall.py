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
"""Launch configuration for the verified Orange ReMax image.

Pass this file as extra_rcall_configs to twdev create-ray-devbox and set
skip_rcall_user_config=True. Baked dependencies are retained; Git source is
registered without invoking the historical full TorchFlow setup recipe.
"""

DOCKER_IMAGE = (
    "iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830"
)
CODE_INCLUDE_PATHS = ["openai", "verl"]
UPLOAD_USER_CONFIG = False
EXTRA_SETUP = """set -e
uv pip install --python /opt/oai/bin/python3 --no-deps --no-build-isolation \\
  -e /root/code/openai/torchflow \\
  -e /root/code/openai/distributed/rayfract
"""
