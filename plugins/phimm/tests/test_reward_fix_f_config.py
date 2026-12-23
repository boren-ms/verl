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
"""Reward fix F arm B differs from mixed_cjkchar_jpyn only in the six lang/fmt vote modes and run names."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import recipe.phimm

RELEASE_DIR = Path(recipe.phimm.__file__).parent / "config/v2611_dev/v2_release"
PARENT = "remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyn"


def _flat(node, prefix=""):
    if isinstance(node, dict):
        return {k: v for key, value in node.items() for k, v in _flat(value, f"{prefix}{key}.").items()}
    if isinstance(node, list):
        return {k: v for index, value in enumerate(node) for k, v in _flat(value, f"{prefix}{index}.").items()}
    return {prefix[:-1]: node}


def _load(name):
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(RELEASE_DIR), version_base=None):
        config = compose(config_name=name, overrides=["actor_rollout_ref.model.path=dummy"])
    return _flat(OmegaConf.to_container(config, resolve=True))


def test_arm_b_changes_only_lang_fmt_votes_and_run_names():
    parent, arm_b = _load(PARENT), _load(f"{PARENT}_fF")
    assert parent.keys() == arm_b.keys()
    changed = {key for key in parent if parent[key] != arm_b[key]}
    votes = {
        f"rewards.{route}.reward_kwargs.measures.{measure}.vote"
        for route in ("train_librispeech", "train_formatted_identity", "train_aishell1_char")
        for measure in ("lang", "fmt")
    }
    assert {key: (parent[key], arm_b[key]) for key in votes} == {key: ("abs", "delta") for key in votes}
    names = changed - votes
    assert all("experiment_name" in key or key.endswith(("_dir", "VLLM_CACHE_ROOT")) for key in names), names
    assert arm_b["trainer.nnodes"] == 4
    assert arm_b["actor_rollout_ref.model.use_fused_kernels"] is False
