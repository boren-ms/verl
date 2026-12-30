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
"""Unit tests for core ReMax RMS exclusivity, X1a interleaved batching, X1a+ parallel scoring, and Plan A recipe."""

import os
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import datasets
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from test_agent_loop import agent_loop, multi_turn_loop  # noqa: F401
from test_segment_cf import REWARD, cf_loop, response, run_training  # noqa: F401

import recipe.phimm
from recipe.phimm.agentic import segment_cf
from recipe.phimm.agentic.dataset import _combine_datasets, _interleave_long_batches
from recipe.phimm.agentic.segment_cf import (
    cf_beta,
    cf_score_workers,
    counterfactual_scores,
    counterfactual_scores_parallel,
)

OmegaConf.register_new_resolver("eval", lambda expr: eval(expr, {"__builtins__": {}}, {}), replace=True)

CONFIG_DIR = str(Path(recipe.phimm.__file__).resolve().parent / "config")


def _trainer_module(monkeypatch):
    try:
        import transfer_queue  # noqa: F401
    except ImportError:
        fake = SimpleNamespace(kv_batch_get=None, kv_batch_put=None, load_checkpoint=None, KVBatchMeta=SimpleNamespace)
        monkeypatch.setitem(sys.modules, "transfer_queue", fake)
    from recipe.phimm.agentic import trainer

    return trainer


def _run_hook(monkeypatch, *, rms, min_segments=1, segnorm=False, opd=None):
    module = _trainer_module(monkeypatch)
    calls = []

    class Base:
        def _compute_advantage(self, batch, metrics):
            calls.append(batch)
            return batch

    class Trainer(module.ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    cfg = {
        "algorithm": {
            "adv_estimator": "remax",
            "remax_norm_by_rms": rms,
            "remax_norm_min_segments": min_segments,
        },
        "asr": {"segment_cf": {"enable": segnorm, "alpha": 0, "beta": 1, "normalize_per_segment": segnorm}},
    }
    if opd:
        cfg["opd"] = {"teacher_path": opd}
    trainer.config = OmegaConf.create(cfg)
    monkeypatch.setattr(module, "opd_teacher_path", lambda config: config.get("opd", {}).get("teacher_path"))
    monkeypatch.setattr(module, "opd_fused_old_log_prob", lambda config: False)
    marker = object()
    assert trainer._compute_advantage(marker, {}) is marker
    assert calls == [marker]


def test_main_asr_remax_entrypoint_import_and_validation(monkeypatch):
    # B1 regression: importing main_asr_remax must succeed without ImportError or GPU/OPD heavy imports,
    # and fail closed on mutually exclusive RMS + segnorm/OPD configs before touching run_ppo.
    from recipe.phimm import main_asr_remax

    assert callable(main_asr_remax.opd_teacher_path)
    raw_main = main_asr_remax.main.__wrapped__
    base_cfg = OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "remax", "remax_norm_by_rms": True, "remax_norm_min_segments": 4},
            "asr": {"segment_cf": {"enable": True, "alpha": 0.0, "beta": 1.0, "normalize_per_segment": True}},
            "actor_rollout_ref": {"model": {"path": "az://ckpt/hf"}},
            "trainer": {"experiment_name": "test_run"},
        }
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        raw_main(base_cfg)

    # Default-off config passes validation and stops at missing model.path before importing verl.trainer.main_ppo.
    default_off = OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "remax", "remax_norm_by_rms": False, "remax_norm_min_segments": 1},
            "asr": {"segment_cf": {"enable": False}},
            "actor_rollout_ref": {"model": {"path": ""}},
            "trainer": {"experiment_name": "test_run"},
        }
    )
    with pytest.raises(ValueError, match="actor_rollout_ref.model.path"):
        raw_main(default_off)


def test_core_remax_rms_exclusivity_fail_closed(monkeypatch):
    _run_hook(monkeypatch, rms=True, min_segments=4, segnorm=False, opd=None)
    _run_hook(monkeypatch, rms=False, min_segments=1, segnorm=False, opd=None)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run_hook(monkeypatch, rms=True, segnorm=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run_hook(monkeypatch, rms=True, opd="az://teacher/hf")
    with pytest.raises(ValueError, match="integer >= 1"):
        _run_hook(monkeypatch, rms=True, min_segments=0)


def test_x1a_interleave_strided_worker_distribution():
    # 256 short rows + 16 long rows, bs=16, period=4, heavy_per_batch=4 (num_workers=4 -> stride=4).
    # Each cycle uses 60 short + 4 heavy rows -> 4 full cycles (240 short + 16 heavy) + 16 leftover short.
    short_ds = datasets.Dataset.from_dict({"data_source": ["short_src"] * 256, "row_id": list(range(256))})
    long_ds = datasets.Dataset.from_dict({"data_source": ["lf_src"] * 16, "row_id": list(range(1000, 1016))})
    cfg = OmegaConf.create(
        {
            "shuffle": False,
            "seed": 42,
            "train_batch_size": 16,
            "mix": [
                {
                    "shuffle": True,
                    "datasource": [
                        {"name": "short_src", "sample": 256, "shuffle": True},
                        {"name": "lf_src", "sample": 16, "shuffle": True},
                    ],
                }
            ],
            "interleaved_long_batch": {
                "enable": True,
                "sources": ["lf_src"],
                "period": 4,
                "heavy_per_batch": 4,
            },
        }
    )
    out = _combine_datasets([short_ds, long_ds], cfg, is_train=True)
    assert len(out) == 256 + 16

    sources = out["data_source"]
    bs = 16
    for step in range(len(out) // bs):
        batch_sources = sources[step * bs : (step + 1) * bs]
        if step < 16 and (step + 1) % 4 == 0:
            # Heavy step: exactly 4 heavy rows at strided positions 0, 4, 8, 12.
            heavy_pos = [i for i, s in enumerate(batch_sources) if s == "lf_src"]
            assert heavy_pos == [0, 4, 8, 12]
            # Verify TensorDict.chunk(4) (exact AgentLoopManagerTQ dispatch) sends 1 heavy prompt to each worker!
            td = TensorDict(
                {"is_heavy": torch.tensor([1 if s == "lf_src" else 0 for s in batch_sources])}, batch_size=bs
            )
            chunks = td.chunk(4)
            assert [int(c["is_heavy"].sum().item()) for c in chunks] == [1, 1, 1, 1]
        else:
            assert all(s == "short_src" for s in batch_sources)


def test_x1a_real_scale_bs128_period16_workers8():
    # Exact Plan A geometry & real budget: 317,878 short + 1,244 long = 319,122 rows (B2 regression).
    # 155 full cycles (155 * 2040 = 316,200 short + 155 * 8 = 1,240 heavy) + 1,678 tail short + 4 tail heavy.
    # Pure permutation: len(out) == 319,122 == expected_training_rows, and first 400 steps see exactly
    # 25 heavy steps (200 longform parents) strided at [0, 16, 32, 48, 64, 80, 96, 112].
    n_short, n_heavy = 317878, 1244
    combined = datasets.Dataset.from_dict(
        {"data_source": ["short"] * n_short + ["lf"] * n_heavy, "idx": list(range(n_short + n_heavy))}
    )
    out = _interleave_long_batches(
        combined,
        {"enable": True, "sources": ["lf"], "period": 16, "heavy_per_batch": 8},
        train_batch_size=128,
    )
    assert len(out) == n_short + n_heavy == 319122
    sources = out["data_source"]
    assert sources.count("lf") == n_heavy and sources.count("short") == n_short

    heavy_steps = 0
    for step in range(400):
        batch = sources[step * 128 : (step + 1) * 128]
        if (step + 1) % 16 == 0:
            heavy_steps += 1
            assert [i for i, s in enumerate(batch) if s == "lf"] == [0, 16, 32, 48, 64, 80, 96, 112]
            if step == 15:
                td = TensorDict({"is_heavy": torch.tensor([1 if s == "lf" else 0 for s in batch])}, batch_size=128)
                assert [int(c["is_heavy"].sum().item()) for c in td.chunk(8)] == [1] * 8
        else:
            assert all(s == "short" for s in batch)
    assert heavy_steps == 25


def test_x1a_disabled_and_validation_errors():
    ds = datasets.Dataset.from_dict({"data_source": ["short"] * 16 + ["lf"] * 4})
    assert _interleave_long_batches(ds, {"enable": False}, train_batch_size=8) is ds
    with pytest.raises(ValueError, match="accepts"):
        _interleave_long_batches(ds, {"enable": True, "unknown": 1}, train_batch_size=8)
    with pytest.raises(ValueError, match="evenly divide"):
        _interleave_long_batches(
            ds, {"enable": True, "sources": ["lf"], "period": 2, "heavy_per_batch": 3}, train_batch_size=8
        )
    with pytest.raises(ValueError, match="non-heavy slots"):
        _interleave_long_batches(
            ds, {"enable": True, "sources": ["lf"], "period": 1, "heavy_per_batch": 8}, train_batch_size=8
        )
    with pytest.raises(ValueError, match="matched 0 rows"):
        _interleave_long_batches(
            ds, {"enable": True, "sources": ["missing"], "period": 2, "heavy_per_batch": 2}, train_batch_size=8
        )
    # Fail-closed when heavy rows are insufficient for all full cycles (never silently cycle/duplicate).
    too_few = datasets.Dataset.from_dict({"data_source": ["short"] * 28 + ["lf"] * 2})
    with pytest.raises(ValueError, match="Not enough heavy rows"):
        _interleave_long_batches(
            too_few, {"enable": True, "sources": ["lf"], "period": 2, "heavy_per_batch": 2}, train_batch_size=8
        )


def test_x1aplus_parallel_scoring_bitwise_identical_and_timeout(cf_loop, monkeypatch):  # noqa: F811
    assert cf_score_workers({}) == 1
    assert cf_score_workers({"asr": {"segment_cf": {"score_workers": 4}}}) == 4
    for bad in (0, -2, True, "4", 1.5):
        with pytest.raises(ValueError, match="score_workers"):
            cf_score_workers({"asr": {"segment_cf": {"score_workers": bad}}})
        with pytest.raises(ValueError, match="score_workers"):
            cf_beta(
                {
                    "algorithm": {"adv_estimator": "remax"},
                    "asr": {"segment_cf": {"enable": True, "score_workers": bad}},
                }
            )

    minimal_cfg = {"reward_map": {"lf": "train_librispeech"}, "rewards": {"train_librispeech": REWARD}}
    score_row = {"data_source": "lf", "reward_model": {"ground_truth": "alpha beta gamma delta epsilon"}}
    extra_info = {"language": "English"}
    greedy = [response("alpha"), response("beta"), response("gamma"), response("delta"), response("epsilon")]
    sampled = [response("alpha"), response("wrong"), response("gamma"), response("delta"), response("oops")]

    from recipe.phimm.agentic.scoring import score_response

    serial = counterfactual_scores(
        lambda cand: score_response(minimal_cfg, score_row, cand, extra_info=extra_info)["score"],
        sampled,
        greedy,
        timeout_seconds=30.0,
        uid="test-uid",
    )
    parallel = counterfactual_scores_parallel(
        minimal_cfg,
        score_row,
        extra_info,
        sampled,
        greedy,
        timeout_seconds=30.0,
        uid="test-uid",
        workers=2,
    )
    assert parallel["score_calls"] == serial["score_calls"]
    assert struct.pack("!d", parallel["R"]) == struct.pack("!d", serial["R"])
    assert struct.pack("!d", parallel["R_greedy"]) == struct.pack("!d", serial["R_greedy"])
    assert [struct.pack("!d", x) for x in parallel["d"]] == [struct.pack("!d", x) for x in serial["d"]]

    # End-to-end through ASRAgentLoop with score_workers=2 vs score_workers=1
    loop, rows = cf_loop
    _, outs_serial = run_training(
        loop, rows, {"segment_cf": {"enable": True, "alpha": 0.0, "beta": 1.0, "min_segments": 2, "score_workers": 1}}
    )
    _, outs_parallel = run_training(
        loop, rows, {"segment_cf": {"enable": True, "alpha": 0.0, "beta": 1.0, "min_segments": 2, "score_workers": 2}}
    )
    assert [struct.pack("!d", o.reward_score) for o in outs_parallel] == [
        struct.pack("!d", o.reward_score) for o in outs_serial
    ]

    # B3 regressions: real child-process PID/Process tracking on timeout, crash, and cold-start race.
    slow_module = Path(__file__).resolve().parent / "_tmp_slow_scorer_test.py"
    pid_file = Path(__file__).resolve().parent / "_tmp_slow_scorer_pids.txt"
    try:
        slow_module.write_text(
            "import os, time\n"
            "def sleep_score(solution_str, ground_truth, extra_info=None, **kw):\n"
            "    pid_path = (extra_info or {}).get('pid_file')\n"
            "    if pid_path:\n"
            "        with open(pid_path, 'a') as fh:\n"
            "            fh.write(f'{os.getpid()}\\n')\n"
            "    time.sleep(30)\n"
            "    return {'score': 1.0}\n"
            "def crash_score(solution_str, ground_truth, extra_info=None, **kw):\n"
            "    os._exit(1)\n"
        )
        monkeypatch.syspath_prepend(str(slow_module.parent))
        # Ensure spawned children also find the temp module via PYTHONPATH.
        old_pp = os.environ.get("PYTHONPATH", "")
        monkeypatch.setenv("PYTHONPATH", f"{slow_module.parent}:{old_pp}" if old_pp else str(slow_module.parent))

        def _assert_pids_dead(pids):
            assert pids, "Expected real child worker processes to be spawned and captured before teardown"
            for pid in pids:
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)

        # B3 regression 1: blocking scorer hits timeout -> real spawned workers terminated & reaped, pool rebuilt.
        slow_cfg = {
            "reward_map": {"lf": "slow"},
            "rewards": {"slow": {"path": slow_module.stem, "name": "sleep_score", "reward_kwargs": {}}},
        }
        segment_cf._shutdown_cf_pool()
        # Warm the pool with a fast call first so we capture the live Process objects BEFORE timeout tears them down.
        warmed = counterfactual_scores_parallel(
            minimal_cfg, score_row, extra_info, sampled[:2], greedy[:2], timeout_seconds=30.0, uid="warm", workers=2
        )
        assert len(warmed["d"]) == 2
        old_handle = segment_cf._CF_POOL
        assert old_handle is not None
        captured_procs = list((old_handle.pool._processes or {}).values())
        assert len(captured_procs) == 2 and all(p.is_alive() for p in captured_procs)
        captured_pids = [p.pid for p in captured_procs]

        with pytest.raises(TimeoutError, match="scoring deadline exceeded"):
            counterfactual_scores_parallel(
                slow_cfg,
                score_row,
                {**extra_info, "pid_file": str(pid_file)},
                sampled[:2],
                greedy[:2],
                timeout_seconds=0.2,
                uid="timeout-reap",
                workers=2,
            )
        assert segment_cf._CF_POOL is None
        assert old_handle.closed is True
        assert all(not p.is_alive() for p in captured_procs)
        _assert_pids_dead(captured_pids)

        # Next normal request lazily rebuilds a healthy pool and succeeds.
        recovered = counterfactual_scores_parallel(
            minimal_cfg,
            score_row,
            extra_info,
            sampled,
            greedy,
            timeout_seconds=30.0,
            uid="after-timeout",
            workers=2,
        )
        assert [struct.pack("!d", x) for x in recovered["d"]] == [struct.pack("!d", x) for x in serial["d"]]

        # B3 regression 2: cold-pool submit overlapping with concurrent invalidation/teardown (zero leaked children).
        segment_cf._shutdown_cf_pool()
        cold_handle = segment_cf._get_cf_pool(2)
        orig_spawn = cold_handle.pool._spawn_process
        spawned_procs = []
        spawn_started = threading.Event()
        release_spawn = threading.Event()

        def tracked_spawn():
            orig_spawn()
            spawned_procs.extend(p for p in (cold_handle.pool._processes or {}).values() if p not in spawned_procs)
            spawn_started.set()
            # Hold inside submit()'s handle.lock while another thread calls _invalidate_cf_pool(cold_handle).
            release_spawn.wait(timeout=5.0)

        monkeypatch.setattr(cold_handle.pool, "_spawn_process", tracked_spawn)
        submit_errors = []

        def run_cold_submit():
            try:
                counterfactual_scores_parallel(
                    slow_cfg,
                    score_row,
                    extra_info,
                    sampled[:2],
                    greedy[:2],
                    timeout_seconds=0.3,
                    uid="cold-race",
                    workers=2,
                )
            except BaseException as exc:  # noqa: BLE001
                submit_errors.append(exc)

        t_submit = threading.Thread(target=run_cold_submit)
        t_destroy = threading.Thread(target=lambda: segment_cf._invalidate_cf_pool(cold_handle))
        t_submit.start()
        assert spawn_started.wait(timeout=10.0), "Cold-pool _spawn_process did not start"
        t_destroy.start()
        # Let t_destroy block on cold_handle.lock while t_submit finishes spawning and leaves submit.
        release_spawn.set()
        t_submit.join(timeout=15.0)
        t_destroy.join(timeout=15.0)
        assert not t_submit.is_alive() and not t_destroy.is_alive()
        assert segment_cf._CF_POOL is None and cold_handle.closed is True
        assert spawned_procs, "Expected at least one worker spawned during cold submit"
        assert all(not p.is_alive() for p in spawned_procs)
        _assert_pids_dead([p.pid for p in spawned_procs])
        assert submit_errors, "Cold submit overlapping teardown must fail closed"

        # Pool cleanly rebuilds after cold-start teardown race.
        recovered_after_race = counterfactual_scores_parallel(
            minimal_cfg,
            score_row,
            extra_info,
            sampled,
            greedy,
            timeout_seconds=30.0,
            uid="after-cold-race",
            workers=2,
        )
        assert [struct.pack("!d", x) for x in recovered_after_race["d"]] == [struct.pack("!d", x) for x in serial["d"]]

        # B3 regression 3: crashing child triggers BrokenProcessPool -> pool invalidated, next call succeeds.
        crash_cfg = {
            "reward_map": {"lf": "crash"},
            "rewards": {"crash": {"path": slow_module.stem, "name": "crash_score", "reward_kwargs": {}}},
        }
        with pytest.raises(RuntimeError, match="scorer failed"):
            counterfactual_scores_parallel(
                crash_cfg,
                score_row,
                extra_info,
                sampled[:2],
                greedy[:2],
                timeout_seconds=30.0,
                uid="crash-reap",
                workers=2,
            )
        assert segment_cf._CF_POOL is None
        recovered_after_crash = counterfactual_scores_parallel(
            minimal_cfg,
            score_row,
            extra_info,
            sampled,
            greedy,
            timeout_seconds=30.0,
            uid="after-crash",
            workers=2,
        )
        assert [struct.pack("!d", x) for x in recovered_after_crash["d"]] == [struct.pack("!d", x) for x in serial["d"]]
    finally:
        slow_module.unlink(missing_ok=True)
        pid_file.unlink(missing_ok=True)
        segment_cf._shutdown_cf_pool()


def test_cjk_char_identity_preserves_japanese_punctuation_reward():
    from recipe.phimm.reward.asr_vote import compute_score

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="v2611_dev/v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_1c_x1a_probe400"
        )
    kwargs = OmegaConf.to_container(cfg.rewards.train_cjk_char_identity.reward_kwargs, resolve=True)
    ref = "走ったら何時間ぐらいかかる？"
    greedy = "走ったら何時間ぐらいかかる"
    with_punc = "走ったら何時間ぐらいかかる？"
    base_res = compute_score(greedy, ref, extra_info={"language": "Japanese"}, **kwargs)
    extra = {"language": "Japanese", "greedy_hyp": greedy, "greedy_reward": base_res}
    s_with = compute_score(with_punc, ref, extra_info=extra, **kwargs)["score"]
    s_without = compute_score(greedy, ref, extra_info=extra, **kwargs)["score"]
    assert s_with > s_without

    # Under train_aishell1_char (openasr_ml), punctuation is stripped so both tie.
    old_kwargs = OmegaConf.to_container(cfg.rewards.train_aishell1_char.reward_kwargs, resolve=True)
    old_base = compute_score(greedy, ref, extra_info={"language": "Japanese"}, **old_kwargs)
    old_extra = {"language": "Japanese", "greedy_hyp": greedy, "greedy_reward": old_base}
    old_with = compute_score(with_punc, ref, extra_info=old_extra, **old_kwargs)["score"]
    old_without = compute_score(greedy, ref, extra_info=old_extra, **old_kwargs)["score"]
    assert old_with == pytest.approx(old_without)


def _flat(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        if not obj and prefix:
            out[prefix] = {}
        for k, v in obj.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        if not obj and prefix:
            out[prefix] = []
        for i, v in enumerate(obj):
            out.update(_flat(v, f"{prefix}.{i}" if prefix else str(i)))
    else:
        out[prefix] = obj
    return out


def test_plan_a_1c_x1a_probe400_recipe_strict_diff_vs_d2400():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        d2400 = OmegaConf.to_container(
            compose(config_name="v2611_dev/v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_2400"),
            resolve=True,
        )
        plan_a = OmegaConf.to_container(
            compose(
                config_name="v2611_dev/v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_cjkchar_jpyntrain_opt_d2400_1c_x1a_probe400"
            ),
            resolve=True,
        )

    assert plan_a["algorithm"]["remax_norm_by_rms"] is True
    assert plan_a["algorithm"]["remax_norm_min_segments"] == 4
    assert plan_a["asr"]["segment_cf"] == {
        "enable": True,
        "alpha": 0.0,
        "beta": 1.0,
        "min_segments": 4,
        "normalize_per_segment": False,
        "score_workers": 4,
        "timeout_seconds": 660.0,
    }
    assert plan_a["data"]["interleaved_long_batch"] == {
        "enable": True,
        "sources": ["quartr_b2_2nd33_lf10m_rs2030"],
        "period": 16,
        "heavy_per_batch": 8,
    }
    assert plan_a["asr"]["full_batch_actor_update"] is False
    assert plan_a["actor_rollout_ref"]["model"]["use_fused_kernels"] is False
    assert plan_a["reward_map"]["jpyn_train_display"] == "train_cjk_char_identity"
    assert plan_a["reward_map"]["jpyn_train"] == "train_aishell1_char"
    assert plan_a["reward_map"]["quartr_b2_2nd33_lf10m_rs2030"] == "train_librispeech"

    flat_d, flat_a = _flat(d2400), _flat(plan_a)
    removed = set(flat_d) - set(flat_a)
    assert not removed, sorted(removed)

    added = set(flat_a) - set(flat_d)
    assert all(
        k.startswith(
            (
                "_quartr_b2_2nd33_lf10m_train.",
                "data.train_data.17.",
                "data.mix.0.datasource.22.",
                "data.interleaved_long_batch.",
                "reward_map.quartr_b2_2nd33_lf10m_rs2030",
            )
        )
        or k in {"trainer.val_at_end", "asr.segment_cf.score_workers"}
        for k in added
    ), sorted(added)

    changed = {k for k in flat_d if flat_d[k] != flat_a[k]}
    expected_changed = {
        "algorithm.remax_norm_by_rms",
        "algorithm.remax_norm_min_segments",
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.prometheus.served_model_name",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_warmup_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "asr.expected_training_rows",
        "asr.expected_training_steps",
        "asr.segment_cf.enable",
        "asr.segment_cf.alpha",
        "asr.segment_cf.beta",
        "asr.segment_cf.min_segments",
        "asr.segment_cf.timeout_seconds",
        "reward_map.jpyn_train_display",
        "trainer.total_training_steps",
        "trainer.test_freq",
        "trainer.resume_mode",
        "trainer.resume_from_path",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.default_hdfs_dir",
        "trainer.validation_data_dir",
        "asr.validation_remote_dir",
        "actor_rollout_ref.rollout.trace.experiment_name",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT",
    }
    assert changed == expected_changed, sorted(changed ^ expected_changed)
    assert (
        flat_a["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
        != flat_d["ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT"]
    )
