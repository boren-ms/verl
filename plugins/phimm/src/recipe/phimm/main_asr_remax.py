"""Selected Qwen ASR recipe on main's agentic V1 PPO/ReMax training stack."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf, open_dict

from recipe.phimm.agentic.reference_traj import validate_reference_config
from recipe.phimm.agentic.segment_cf import cf_beta
from recipe.phimm.utils.env import prepare_ray_env

OmegaConf.register_new_resolver("eval", lambda expr: eval(expr, {"__builtins__": {}}, {}), replace=True)


@hydra.main(config_path="config/v2611_dev/main", config_name="remax_main_base3a_2611r2", version_base=None)
def main(config):
    cf_beta(config)
    validate_reference_config(config)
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
