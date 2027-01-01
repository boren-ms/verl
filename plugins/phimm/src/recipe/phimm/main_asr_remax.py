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
"""Selected Qwen ASR recipe on main's agentic V1 PPO/ReMax training stack."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf, open_dict

from recipe.phimm.agentic.distill import opd_teacher_path
from recipe.phimm.agentic.segment_cf import cf_beta, cf_duration_scale_cap, cf_segment_normalize
from recipe.phimm.utils.env import prepare_ray_env
from verl.trainer.ppo.core_algos import remax_norm_by_rms_enabled, remax_norm_min_segments

OmegaConf.register_new_resolver("eval", lambda expr: eval(expr, {"__builtins__": {}}, {}), replace=True)


@hydra.main(config_path="config/v2611_dev/main", config_name="remax_main_base3a_2611r2", version_base=None)
def main(config):
    cf_beta(config)
    segnorm = cf_segment_normalize(config)
    dur_cap = cf_duration_scale_cap(config)
    remax_rms = remax_norm_by_rms_enabled(config.get("algorithm"))
    remax_norm_min_segments(config.get("algorithm"))
    opd_enabled = bool(opd_teacher_path(config))
    if remax_rms and (segnorm or opd_enabled):
        raise ValueError(
            "algorithm.remax_norm_by_rms is mutually exclusive with asr.segment_cf.normalize_per_segment and OPD"
        )
    if dur_cap is not None and (remax_rms or segnorm or opd_enabled):
        raise ValueError(
            "asr.segment_cf.duration_scale_cap is mutually exclusive with algorithm.remax_norm_by_rms, "
            "asr.segment_cf.normalize_per_segment, and OPD"
        )
    if not config.actor_rollout_ref.model.path:
        raise ValueError("Set actor_rollout_ref.model.path to a verified HF checkpoint")
    if not config.trainer.experiment_name or config.trainer.experiment_name == "remax_main_base3a_2611r2":
        raise ValueError("Set trainer.experiment_name to a unique reproduction name before launching")
    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo

    runner_options = {}
    if config.asr.get("colocate_queue_on_driver", False):
        import ray

        # Node-local checkpoint files remain readable by all queue storage actors.
        # GPU training and rollout still use the full configured two-node pool.
        node_resource = f"node:{ray.util.get_node_ip_address()}"
        with open_dict(config.transfer_queue.backend.SimpleStorage):
            config.transfer_queue.backend.SimpleStorage.required_node_resource = node_resource
        runner_options["resources"] = {node_resource: 0.001}

    prepare_ray_env(config)
    destination = Path(config.trainer.default_local_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # Custom OmegaConf resolvers are process-local and are not sent to Ray workers.
    OmegaConf.resolve(config)
    OmegaConf.save(config, destination / "effective_config.yaml", resolve=True)
    if runner_options:
        run_ppo(config, task_runner_class=TaskRunnerV1, task_runner_options=runner_options)
    else:
        run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
