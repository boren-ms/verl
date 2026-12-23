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
"""Full OpenASR evaluation using the same agent loop and scoring adapter."""

import hydra
from recipe.phimm.main_asr_remax import main as run_recipe


@hydra.main(config_path="config/v2611_dev/eval", config_name="eval_openfull_zip", version_base=None)
def main(source):
    if not source.trainer.val_only or source.actor_rollout_ref.model.lora_rank != 0:
        raise ValueError("Evaluation requires val_only and a merged model (lora_rank=0)")
    run_recipe.__wrapped__(source)


if __name__ == "__main__":
    main()
