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
