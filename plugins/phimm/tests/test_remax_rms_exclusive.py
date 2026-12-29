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
"""algorithm.remax_norm_by_rms fails closed at the ASR advantage hook entry when combined with per-segment
normalization or OPD, and is a no-op for the hook otherwise."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import recipe.phimm


def trainer_module(monkeypatch):
    try:
        import transfer_queue  # noqa: F401
    except ImportError:
        fake = SimpleNamespace(kv_batch_get=None, kv_batch_put=None, load_checkpoint=None, KVBatchMeta=SimpleNamespace)
        monkeypatch.setitem(sys.modules, "transfer_queue", fake)
    from recipe.phimm.agentic import trainer

    return trainer


def run_hook(monkeypatch, rms, normalize=False, opd=None):
    module = trainer_module(monkeypatch)
    calls = []

    class Base:
        def _compute_advantage(self, batch, metrics):
            calls.append(batch)
            return batch

    class Trainer(module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    cfg = {
        "algorithm": {"adv_estimator": "remax", "remax_norm_by_rms": rms},
        "asr": {"segment_cf": {"enable": normalize, "alpha": 0, "beta": 1, "normalize_per_segment": normalize}},
    }
    if opd:
        cfg["opd"] = {"teacher_path": opd}
    trainer.config = OmegaConf.create(cfg)
    monkeypatch.setattr(module, "opd_teacher_path", lambda config: config.get("opd", {}).get("teacher_path"))
    monkeypatch.setattr(module, "opd_fused_old_log_prob", lambda config: False)
    batch = SimpleNamespace(keys=["a_0_0"], tags=[{}], partition_id="train")
    return trainer._compute_advantage(batch, {}), calls, batch


def test_rms_alone_passes_through(monkeypatch):
    out, calls, batch = run_hook(monkeypatch, rms=True)
    assert out is batch and calls == [batch]


def test_default_off_passes_through(monkeypatch):
    out, calls, batch = run_hook(monkeypatch, rms=False)
    assert out is batch and calls == [batch]


def test_rms_with_segment_normalization_fails_closed(monkeypatch):
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_hook(monkeypatch, rms=True, normalize=True)


def test_rms_with_opd_fails_closed(monkeypatch):
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_hook(monkeypatch, rms=True, opd="az://teacher")


@pytest.mark.parametrize("bad", ["true", 1, None])
def test_rms_non_bool_fails_closed(monkeypatch, bad):
    with pytest.raises(ValueError, match="boolean"):
        run_hook(monkeypatch, rms=bad)


def test_b2_short_recipe_default_off():
    root = Path(recipe.phimm.__file__).parent
    verl_cfg = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    OmegaConf.register_new_resolver("eval", lambda e: eval(e, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(root / "config"), version_base=None):
        cfg = compose(
            config_name="v2611_dev/earnings/prompt_ctx/remax_2611s3a_b2_2nd33_only",
            overrides=[f"hydra.searchpath=[file://{verl_cfg}]"],
        )
    assert cfg.algorithm.remax_norm_by_rms is False
    assert cfg.algorithm.adv_estimator == "remax"
    assert cfg.asr.segment_cf.enable is False and cfg.asr.segment_cf.normalize_per_segment is False
