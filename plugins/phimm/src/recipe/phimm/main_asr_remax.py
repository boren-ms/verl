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

"""Selected Qwen ASR recipe on main's agentic V1 PPO/ReMax training stack."""

import os
import sysconfig
from pathlib import Path

import hydra
from omegaconf import OmegaConf, open_dict

from recipe.phimm.utils.env import EnvMgr

OmegaConf.register_new_resolver("eval", lambda expr: eval(expr, {"__builtins__": {}}, {}), replace=True)


@hydra.main(
    config_path="config/v2611_dev/earnings/prompt_ctx",
    config_name="remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256",
    version_base=None,
)
def main(config):
    if not config.actor_rollout_ref.model.path:
        raise ValueError("Set actor_rollout_ref.model.path to a verified HF checkpoint")
    if not config.trainer.experiment_name:
        raise ValueError("Set trainer.experiment_name to a unique reproduction name before launching")
    import torch

    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo

    runtime_env = config.ray_kwargs.ray_init.runtime_env
    with open_dict(runtime_env):
        runtime_env.env_vars = dict(runtime_env.get("env_vars", {}))
    env = runtime_env.env_vars
    with open_dict(env):
        env.update(EnvMgr().envs())
        # vLLM 0.24 may otherwise discover TileLang's incomplete cudart stub.
        env.VLLM_CUDART_SO_PATH = os.environ.get("VLLM_CUDART_SO_PATH") or str(
            next(
                (Path(sysconfig.get_path("purelib")) / "nvidia").glob(
                    f"*/lib/libcudart.so.{torch.version.cuda.split('.')[0]}"
                )
            )
        )
        for key in ("DATA_PATH", "USER_HOME_PATH", "USER_DATA_PATH", "USER_OUTPUT_PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
    destination = Path(config.trainer.default_local_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # Custom OmegaConf resolvers are process-local and are not sent to Ray workers.
    OmegaConf.resolve(config)
    OmegaConf.save(config, destination / "effective_config.yaml", resolve=True)
    run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
