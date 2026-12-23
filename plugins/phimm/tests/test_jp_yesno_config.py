# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""jp_yesno: rui 24k + 8k as one dataset whose CER pools n_err / n_ref over both rates."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import recipe.phimm
from recipe.phimm.agentic.scoring import aggregate_error_rates

EVAL_DIR = Path(recipe.phimm.__file__).parent / "config/v2611_dev/eval"
MANIFESTS = "az://orngwus2cresco/data/boren/data/Evaluation/ja_short_replies_rui_20261221_v1/manifests/"


def test_eval_config_merges_both_rates_into_one_source():
    OmegaConf.register_new_resolver("eval", lambda t: eval(t, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(EVAL_DIR), version_base=None):
        cfg = compose(config_name="eval_jp_yesno", overrides=["actor_rollout_ref.model.path=dummy"])
    (entries,) = cfg.data.val_data
    assert [entry.jsonl_paths for entry in entries] == [
        MANIFESTS + "ja_short_replies_rui_24k.jsonl",
        MANIFESTS + "ja_short_replies_rui_8k.jsonl",
    ]
    assert {entry.post_process.add_field.fields.data_source for entry in entries} == {"jp_yesno"}
    assert dict(cfg.reward_map) == {"jp_yesno": "cer_ja"}
    assert cfg.rewards.cer_ja.name == "cer_eval"


def test_pooled_cer_is_sum_of_errors_over_sum_of_references():
    # Step-50 counts of the ja_yesno fine-tune: 24k 5/100, 8k 15/100 -> pooled 20/200.
    extra = {"n_err": [5, 15], "n_ref": [100, 100]}
    separate = aggregate_error_rates(["rui_24k", "rui_8k"], extra)
    pooled = aggregate_error_rates(["jp_yesno", "jp_yesno"], extra)
    assert separate["val-core/rui_24k/p_err/mean@1"] == 0.05
    assert separate["val-core/rui_8k/p_err/mean@1"] == 0.15
    assert pooled["val-core/jp_yesno/p_err/mean@1"] == 0.1
