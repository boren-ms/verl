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
import ast
from pathlib import Path
from types import SimpleNamespace


class _Config(dict):
    __getattr__ = dict.__getitem__


def _validation_steps(*, val_at_end=None, test_freq=100, total_steps=256):
    source = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    tree = ast.parse(source.read_text())
    conditions = [
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test).startswith("self.config.trainer.test_freq > 0")
    ]
    assert len(conditions) == 1
    predicate = compile(ast.Expression(body=conditions[0]), str(source), "eval")
    config = _Config(test_freq=test_freq)
    if val_at_end is not None:
        config["val_at_end"] = val_at_end
    trainer = SimpleNamespace(config=SimpleNamespace(trainer=config))
    return [
        step
        for step in range(1, total_steps + 1)
        if eval(
            predicate,
            {"self": SimpleNamespace(config=trainer.config, global_steps=step), "is_last_step": step == total_steps},
        )
    ]


def test_default_preserves_forced_final_validation():
    assert _validation_steps() == [100, 200, 256]
    assert _validation_steps(val_at_end=True) == [100, 200, 256]


def test_b_disables_only_forced_final_validation():
    assert _validation_steps(val_at_end=False) == [100, 200]


def test_disabled_validation_stays_disabled():
    assert _validation_steps(test_freq=0) == []
    assert _validation_steps(test_freq=0, val_at_end=False) == []


def test_periodic_final_step_still_validates():
    assert _validation_steps(val_at_end=False, total_steps=200) == [100, 200]
