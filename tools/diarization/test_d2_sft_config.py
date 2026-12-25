"""使用实际冻结 v2 resolved 配置检查 RFT 的有效控制因素。"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from d2_sft import config_for


def test_effective_config_matches_v2():
    filename = os.environ.get("V2_LAUNCH_CONFIG")
    if not filename:
        pytest.skip("Set V2_LAUNCH_CONFIG to the archived resolved v2 recipe")
    args = SimpleNamespace(
        v2_config=Path(filename),
        model=Path("/unused/model"),
        targets=Path("/unused/targets"),
        run="config-test",
        output=Path("/unused/out"),
        remote="az://unused/out",
        resume=None,
        pause_at=5,
        budget=Path("/unused/budget"),
    )
    config = config_for(args)
    original = json.loads(Path(filename).read_text())["actor_rollout_ref"]
    assert config.optim == original["actor"]["optim"]
    assert config.engine.strategy == original["actor"]["strategy"] == "fsdp2"
    assert config.engine.seed == original["actor"]["fsdp_config"]["seed"] == 42
    assert config.engine.wrap_policy == original["actor"]["fsdp_config"]["wrap_policy"]
    assert config.model.target_modules == original["model"]["target_modules"]
    assert config.model.lora.merge and config.model.lora_rank == 64 and config.model.lora_alpha == 128
    assert config.model.override_config.attn_implementation == "flash_attention_2"
    assert config.trainer.total_epochs == 1 and config.trainer.seed == 0 and config.trainer.save_freq == 25
    assert config.data.train_batch_size == 8 and config.data.micro_batch_size_per_gpu == 1
    args.lr1e6_rerun = True
    rerun = config_for(args)
    assert rerun.optim.lr == 1e-6 and rerun.trainer.kl_limit is None
    assert rerun.trainer.lr1e6_rerun
    unchanged = dict(rerun.optim)
    unchanged["lr"] = original["actor"]["optim"]["lr"]
    assert unchanged == dict(config.optim)
