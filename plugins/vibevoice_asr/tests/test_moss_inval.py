"""In-training M2 validation (moss.inval): window plan, raw-row parity with window_decode, metrics."""

import json
from pathlib import Path

import numpy as np
import pytest
from vibevoice_asr.moss.convert import convert_row
from vibevoice_asr.moss.inval import (
    InvalConfig,
    inval_config,
    manifest_rows,
    metrics_from_summary,
    session_lines,
    session_record,
    window_entry,
    window_slices,
    write_raw,
)
from vibevoice_asr.moss.memory import SessionMemory
from vibevoice_asr.moss.speaker_link import speaker_intervals

SR = 16000


def test_window_slices_match_session_memory():
    """Same windows (offset, samples) as window_decode's SessionMemory over window_plan."""
    from vibevoice_asr.moss.format import window_plan

    for seconds in (152.3, 599.99, 600.0, 899.0, 901.7, 1882.197312, 2105.0):
        n = int(round(seconds * SR))
        wav = np.zeros(n, np.float32)
        mem = SessionMemory(wav, SR, window_plan(n / SR, 600.0, 300.0), use_memory=False)
        expected = []
        while not mem.done():
            audio = mem.next_input()
            expected.append((mem._pending["offset"], len(audio)))
            mem.consume("[0.00][S01]a[1.00]", generated_tokens=1, truncated=False)
        got = [(offset, stop - start) for offset, start, stop in window_slices(n, SR, 600.0, 300.0)]
        assert got == expected, seconds
        assert all(length <= 900 * SR for _, length in got)


def _offline_row():
    raws = [
        "[1.65][S01]Okay so.[15.44][21.75][S02]No.[23.93]",
        "[2.00][S01]Yes.[4.00][5.00][S02]Right.[9.50]",
        "[0.50][S03]Tail.[30.00]",
    ]
    lengths = [600.0, 600.0, 682.197]
    windows = []
    for k, (raw, length) in enumerate(zip(raws, lengths, strict=True)):
        windows.append(
            {
                "index": k,
                "offset": 600.0 * k,
                "length": length,
                "prefix_len": 0.0,
                "exemplars": [],
                "select_stats": {},
                "raw": raw,
                "local_to_global": {},
                "exemplar_local": [],
                "followed": [],
                "literal_followed": [],
                "map_counts": {},
                "fallback": [],
                "prompt_len": 7926,
                "generated_tokens": 10 + k,
                "truncated": False,
                "finish_reason": "stop",
                "input_s": length,
                "step_elapsed_s": 1.0,
                "step_batch": 2,
                "elapsed_s": 0.5,
            }
        )
    return {
        "id": "IB4002",
        "audio_path": "/a/IB4002.wav",
        "duration": 1882.197,
        "window_seconds": 600.0,
        "min_tail_seconds": 300.0,
        "mode": "m1",
        "memory_config": None,
        "seed": 0,
        "windows": windows,
        "elapsed_s": 3.0,
        "generate_s": 1.5,
    }


def _rebuild(offline):
    """The inval row for the same decoded texts, built only from what inval_decode sees."""
    n = int(round(offline["duration"] * SR))
    slices = window_slices(n, SR, 600.0, 300.0)
    windows = [
        window_entry(
            k,
            offset,
            stop - start,
            SR,
            w["raw"],
            prompt_len=None,
            generated_tokens=w["generated_tokens"],
            eos_stop=True,
            max_tokens=20480,
            gen_s=w["elapsed_s"],
        )
        for k, ((offset, start, stop), w) in enumerate(zip(slices, offline["windows"], strict=True))
    ]
    row = {"dataset": "ami-dev", "id": offline["id"], "audio_path": offline["audio_path"]}
    return session_record(row, n, SR, InvalConfig(), windows, offline["elapsed_s"])


def _check_parity(offline, rebuilt):
    a, b = convert_row(offline), convert_row(rebuilt)
    for key in ("raw_response", "n_windows", "n_segments", "n_speakers", "moss_truncated", "moss_loop"):
        assert a[key] == b[key], key
    assert speaker_intervals(offline["windows"]) == speaker_intervals(rebuilt["windows"])
    labels = {k for k in speaker_intervals(offline["windows"])}
    speaker_map = {label: f"spk{i:02d}" for i, label in enumerate(sorted(labels))}
    assert convert_row(offline, speaker_map)["raw_response"] == convert_row(rebuilt, speaker_map)["raw_response"]


def test_session_record_parity_synthetic():
    offline = _offline_row()
    _check_parity(offline, _rebuild(offline))


def test_session_record_parity_offline_seed():
    """Offline seed 600 s M2 raw rows (MOSS_INVAL_PARITY_RAW glob), when available locally."""
    import glob
    import os

    pattern = os.environ.get("MOSS_INVAL_PARITY_RAW")
    if not pattern:
        pytest.skip("set MOSS_INVAL_PARITY_RAW to a details.raw.jsonl glob of the seed 600 s M2 run")
    rows = [json.loads(line) for path in sorted(glob.glob(pattern)) for line in Path(path).read_text().splitlines()]
    assert rows
    for offline in rows:
        rebuilt = _rebuild(offline)
        assert [(w["offset"], round(w["length"], 3)) for w in rebuilt["windows"]] == [
            (w["offset"], round(w["length"], 3)) for w in offline["windows"]
        ], offline["id"]
        _check_parity(offline, rebuilt)


def test_manifest_rows_and_write_raw(tmp_path):
    ami = tmp_path / "ami-dev.jsonl"
    dai = tmp_path / "davidai-test.jsonl"
    ami.write_text('{"id": "B", "audio_path": "/b.wav"}\n{"id": "A", "audio_path": "/a.wav", "duration": 1}\n')
    dai.write_text('{"id": "d1", "audio_path": "/d1.wav"}\n')
    rows = manifest_rows([str(ami), str(dai)])
    assert [(r["dataset"], r["id"]) for r in rows] == [("ami-dev", "B"), ("ami-dev", "A"), ("davidai-test", "d1")]
    cfg = InvalConfig(enable=True, manifests=[str(ami), str(dai)], results_root=str(tmp_path / "results"))
    offline = _offline_row()
    records = []
    for r in rows:
        rec = _rebuild(offline)
        rec.update(id=r["id"], dataset=r["dataset"], audio_path=r["audio_path"])
        records.append(rec)
    expected = {"ami-dev": {"A", "B"}, "davidai-test": {"d1"}}
    paths = write_raw(cfg, "run-s000", records, expected)
    lines = [json.loads(x) for x in paths["ami-dev"].read_text().splitlines()]
    assert [x["id"] for x in lines] == ["A", "B"] and "dataset" not in lines[0]
    assert paths["ami-dev"] == tmp_path / "results/run-s000/ami-dev/w0/details.raw.jsonl"
    with pytest.raises(ValueError, match="decoded 1 recordings"):
        write_raw(cfg, "run-s000", records[1:], expected)


def test_metrics_and_session_lines():
    summary = {
        "DER": {"collar0_all": {"DER": 18.5, "miss": 13.8, "FA": 3.06, "conf": 1.64}},
        "cpWER": 14.85,
        "WER": 16.0,
        "n_sessions": 2,
        "per_session": {
            "der": {"collar0_all": {"s2": {"miss": 1}, "s1": {"miss": 2}}, "collar0.25_nooverlap": {"s1": {}}},
            "text": {"s1": {"length": 10}, "s2": {"length": 5}},
        },
    }
    rec = _rebuild(_offline_row())
    rec["windows"][0]["raw"] = "[0.00][S01]" + "go go go " * 30 + "[9.00]"
    rec["windows"][1]["truncated"] = True
    m = metrics_from_summary("ami-dev", summary, [rec])
    assert m["val/ami_dev/der"] == 18.5 and m["val/ami_dev/fa"] == 3.06 and m["val/ami_dev/cpwer"] == 14.85
    assert m["val/ami_dev/windows"] == 3 and m["val/ami_dev/truncated_windows"] == 1
    assert m["val/ami_dev/loop_windows"] == 1
    lines = session_lines(100, "run-s100", "ami-dev", summary)
    assert [x["session"] for x in lines] == ["s1", "s2"] and lines[0]["text"] == {"length": 10}
    assert lines[1]["der_c025_nooverlap"] is None


def test_inval_config_defaults_and_checks():
    from omegaconf import OmegaConf

    assert inval_config(OmegaConf.create({"asr": {"moss": {}}})).enable is False
    cfg = inval_config(
        OmegaConf.create({"asr": {"moss": {"inval": {"enable": True, "manifests": ["/m/ami-dev.jsonl"]}}}})
    )
    assert cfg.datasets == ["ami-dev"]
    with pytest.raises(ValueError, match="supports"):
        inval_config(
            OmegaConf.create({"asr": {"moss": {"inval": {"enable": True, "manifests": ["/m/ami-ihm.jsonl"]}}}})
        )
    with pytest.raises(ValueError, match="manifests"):
        inval_config(OmegaConf.create({"asr": {"moss": {"inval": {"enable": True}}}}))


class _Tok:
    eos_token_id = 151645

    def decode(self, ids, skip_special_tokens=True):
        return " " + "".join(f"[{i}]" for i in ids if i != self.eos_token_id) + " "


class _Proc:
    tokenizer = _Tok()

    class feature_extractor:  # noqa: N801
        sampling_rate = SR

    def __call__(self, text, audio, return_tensors):
        import torch

        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "input_features": torch.zeros(1, 2),
            "audio_feature_lengths": torch.tensor([2]),
        }


def test_inval_decode_greedy_windows(monkeypatch):
    """inval_decode: official loader, window_plan slices, greedy params, one window_decode-format row."""
    import asyncio
    import sys
    import types
    from types import SimpleNamespace

    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf

    n = int(round(1882.197312 * SR))
    iu = types.ModuleType("moss_transcribe_diarize.inference_utils")
    iu.load_audio_item = lambda path, sampling_rate: np.arange(n, dtype=np.float64) / n
    pkg = types.ModuleType("moss_transcribe_diarize")
    pkg.inference_utils = iu
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize", pkg)
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize.inference_utils", iu)
    monkeypatch.setattr(rl_agent, "moss_processor", lambda path: (_Proc(), "PROMPT", [7, 8]))
    calls = []

    class Server:
        async def generate(self, request_id, prompt_ids, sampling_params, audio_data):
            audio, rate = audio_data[0]
            calls.append((prompt_ids, dict(sampling_params), len(audio), rate, audio.dtype))
            k = len(calls)
            ids = [k, k + 1, _Tok.eos_token_id] if k != 2 else [5] * 4  # window 1 hits the cap
            return SimpleNamespace(token_ids=ids, log_probs=None, extra_fields={})

    agent = rl_agent.MossTrajectoryAgentLoop.__new__(rl_agent.MossTrajectoryAgentLoop)
    agent.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"model": {"path": "/m"}},
            "asr": {
                "moss": {
                    "stop_token_ids": [151645],
                    "inval": {"enable": True, "manifests": ["/x/ami-dev.jsonl"], "max_tokens": 4},
                }
            },
        }
    )
    agent.rollout_config = SimpleNamespace(response_length=20480)
    agent.server_manager = Server()
    row = {"dataset": "ami-dev", "id": "IB4002", "audio_path": "/a/IB4002.wav"}
    out = asyncio.run(agent.run({"temperature": 1.0}, asr_validate=True, moss_inval_json=json.dumps(row)))
    assert [c[2] for c in calls] == [600 * SR, 600 * SR, n - 1200 * SR]
    for prompt_ids, params, _, rate, dtype in calls:
        assert prompt_ids == [7, 8] and rate == SR and dtype == np.float32
        assert params["temperature"] == 0.0 and params["max_tokens"] == 4 and params["stop_token_ids"] == [151645]
    info = out.extra_fields["reward_extra_info"]
    record = json.loads(info["moss_inval_record"])
    assert info["asr_data_source"] == "ami-dev" and out.reward_score == 0.0
    assert record["id"] == "IB4002" and record["mode"] == "m1" and record["duration"] == round(n / SR, 3)
    assert [w["offset"] for w in record["windows"]] == [0.0, 600.0, 1200.0]
    assert [w["raw"] for w in record["windows"]] == ["[1][2]", "[5][5][5][5]", "[3][4]"]
    assert [w["truncated"] for w in record["windows"]] == [False, True, False]
    assert [w["finish_reason"] for w in record["windows"]] == ["stop", "length", "stop"]
    convert_row(record)  # window_decode-compatible
    with pytest.raises(NotImplementedError):
        asyncio.run(agent.run({}, asr_validate=True))


def test_trainer_validate_hook(monkeypatch):
    """_validate: off -> base validation; on -> decode all rows, collect records, evaluate once."""
    import sys
    import types
    from types import SimpleNamespace

    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf
    from vibevoice_asr.moss import inval

    trainer = object.__new__(rl_agent.MossTrainerSync)
    trainer.config = OmegaConf.create({"asr": {"moss": {}}, "data": {}, "trainer": {"experiment_name": "e"}})
    monkeypatch.setattr(rl_agent.ASRTrainerSync, "_validate", lambda self: {"base": 1.0})
    assert trainer._validate() == {"base": 1.0}

    trainer.config = OmegaConf.create(
        {
            "asr": {"moss": {"inval": {"enable": True, "manifests": ["/m/ami-dev.jsonl", "/m/davidai-test.jsonl"]}}},
            "data": {"moss_inval": True},
            "trainer": {"experiment_name": "r4-g1"},
        }
    )
    rows = [{"dataset": "ami-dev", "id": "A"}, {"dataset": "davidai-test", "id": "d"}]
    trainer.val_dataset = SimpleNamespace(rows=rows)
    trainer.val_dataloader = [{"raw_prompt": [0, 1]}]
    trainer.global_steps = 100
    store = {}

    class Batch(dict):
        def __len__(self):
            return 2

    tq = types.ModuleType("transfer_queue")
    tq.kv_batch_put = lambda keys, partition_id, tags: store.update(put=(keys, partition_id))
    tq.kv_clear = lambda keys, partition_id: store.update(cleared=keys)
    tq.kv_batch_get = lambda keys, partition_id, select_fields: {
        "extra_fields": [{"reward_extra_info": {"moss_inval_record": json.dumps(r)}} for r in rows]
        + [{"reward_extra_info": {}}]
    }
    monkeypatch.setitem(sys.modules, "transfer_queue", tq)
    tu = types.ModuleType("verl.utils.tensordict_utils")
    tu.get_tensordict = lambda d: Batch(d)
    tu.assign_non_tensor_data = lambda batch, key, value: batch.__setitem__(key, value)
    monkeypatch.setitem(sys.modules, "verl.utils.tensordict_utils", tu)
    monkeypatch.setattr(sys.modules["verl.utils"], "tensordict_utils", tu, raising=False)
    trainer.agent_loop_manager = SimpleNamespace(generate_sequences=lambda batch: store.update(generated=True))
    sampled = SimpleNamespace(keys=["k1", "k2", "k3"], partition_id="val", tags=[{}, {}, {"is_padding": True}])
    trainer.replay_buffer = SimpleNamespace(sample=lambda global_steps, partition_id, batch_size: (sampled, None))
    seen = {}

    def evaluate(cfg, step, records, expected, code_dir, decode_s):
        seen.update(cfg=cfg, step=step, records=records, expected=expected)
        return {"val/ami_dev/der": 18.5}

    monkeypatch.setattr(inval, "evaluate", evaluate)
    assert trainer._validate() == {"val/ami_dev/der": 18.5}
    assert store["generated"] and store["put"][1] == "val" and store["cleared"] == ["k1", "k2", "k3"]
    assert seen["step"] == 100 and seen["records"] == rows and seen["cfg"].run_prefix == "inval-r4-g1"
    assert seen["expected"] == {"ami-dev": {"A"}, "davidai-test": {"d"}}

    trainer.config.data.moss_inval = False
    with pytest.raises(ValueError, match="moss_inval"):
        trainer._validate()


def test_dataset_inval_rows(tmp_path):
    """val_files = manifests with data.moss_inval: one validation row per recording; train unchanged."""
    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf

    ami = tmp_path / "ami-dev.jsonl"
    ami.write_text('{"id": "A", "audio_path": "/a.wav"}\n{"id": "B", "audio_path": "/b.wav"}\n')
    config = OmegaConf.create({"train_files": str(tmp_path / "train.jsonl"), "moss_inval": True})
    dataset = rl_agent.MossTrajectoryDataset([str(ami)], None, config)
    assert dataset.inval and dataset.validate and len(dataset) == 2
    item = dataset[1]
    assert item["asr_validate"] is True and item["data_source"] == "ami-dev"
    assert json.loads(item["moss_inval_json"]) == {"dataset": "ami-dev", "id": "B", "audio_path": "/b.wav"}
    assert [s["audio_path"] for s in item["asr_segments"]] == ["/b.wav"]
    off = OmegaConf.create({"train_files": str(tmp_path / "train.jsonl"), "moss_inval": False})
    with pytest.raises(Exception):  # noqa: B017 - manifests are not trajectory rows
        rl_agent.MossTrajectoryDataset([str(ami)], None, off)


def test_inval_decode_cancels_sibling_windows_on_failure(monkeypatch):
    """A failing window cancels and drains the other windows of the recording before raising."""
    import asyncio
    import sys
    import types
    from types import SimpleNamespace

    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf

    n = 1800 * SR
    iu = types.ModuleType("moss_transcribe_diarize.inference_utils")
    iu.load_audio_item = lambda path, sampling_rate: np.zeros(n, np.float32)
    pkg = types.ModuleType("moss_transcribe_diarize")
    pkg.inference_utils = iu
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize", pkg)
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize.inference_utils", iu)
    monkeypatch.setattr(rl_agent, "moss_processor", lambda path: (_Proc(), "PROMPT", [7, 8]))
    state = {"started": 0, "finished": 0, "cancelled": 0}

    class Server:
        async def generate(self, request_id, prompt_ids, sampling_params, audio_data):
            state["started"] += 1
            k = state["started"]
            if k == 1:
                await asyncio.sleep(0.01)
                raise RuntimeError("window 0 failed")
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                state["cancelled"] += 1
                raise
            state["finished"] += 1
            return SimpleNamespace(token_ids=[1, _Tok.eos_token_id], log_probs=None, extra_fields={})

    agent = rl_agent.MossTrajectoryAgentLoop.__new__(rl_agent.MossTrajectoryAgentLoop)
    agent.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"model": {"path": "/m"}},
            "asr": {"moss": {"inval": {"enable": True, "manifests": ["/x/ami-dev.jsonl"]}}},
        }
    )
    agent.rollout_config = SimpleNamespace(response_length=20480)
    agent.server_manager = Server()
    row = {"dataset": "ami-dev", "id": "X", "audio_path": "/x.wav"}

    async def main():
        with pytest.raises(RuntimeError, match="window 0 failed"):
            await agent.run({}, asr_validate=True, moss_inval_json=json.dumps(row))
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert pending == []  # nothing of this recording is left running
        await asyncio.sleep(0.3)

    asyncio.run(main())
    assert state == {"started": 3, "finished": 0, "cancelled": 2}


def _fake_pipeline(monkeypatch, tmp_path, *, gpu_fails=False, score_fails=False):
    """Stub inval._run (the subprocess boundary): speaker_link writes a map, score_m2 writes summaries."""
    import subprocess

    from vibevoice_asr.moss import inval

    calls = []

    def run(cmd, log, env):
        calls.append((list(cmd), dict(env)))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("log\n")
        if "vibevoice_asr.moss.speaker_link" in cmd:
            device = cmd[cmd.index("--device") + 1]
            if gpu_fails and device == "cuda":
                raise subprocess.CalledProcessError(1, cmd)
            out = Path(cmd[4])
            out.mkdir(parents=True, exist_ok=True)
            (out / "speaker_map.thr0.4.json").write_text("{}")
            return
        if score_fails:
            raise subprocess.CalledProcessError(2, cmd)
        run_id, datasets = cmd[5], cmd[6].split(",")
        out = Path(cmd[cmd.index("--out") + 1]) / run_id
        out.mkdir(parents=True, exist_ok=True)
        for ds in datasets:
            summary = {
                "DER": {"collar0_all": {"DER": 18.5, "miss": 13.8, "FA": 3.06, "conf": 1.64}},
                "cpWER": 14.85,
                "WER": 16.0,
                "n_sessions": 1,
                "per_session": {"der": {"collar0_all": {"A": {"miss": 1.0}}}, "text": {"A": {"length": 3}}},
            }
            (out / f"{ds}.json").write_text(json.dumps(summary))

    monkeypatch.setattr(inval, "_run", run)
    return calls


def _eval_setup(tmp_path):
    cfg = InvalConfig(
        enable=True,
        manifests=[str(tmp_path / "ami-dev.jsonl")],
        run_prefix="inval-g1",
        results_root=str(tmp_path / "results"),
        link_root=str(tmp_path / "link"),
        scorer_out=str(tmp_path / "out"),
    )
    rec = _rebuild(_offline_row())
    rec.update(id="A")
    return cfg, [rec], {"ami-dev": {"A"}}


def test_evaluate_end_to_end_with_stubbed_subprocesses(monkeypatch, tmp_path):
    from vibevoice_asr.moss.inval import evaluate

    calls = _fake_pipeline(monkeypatch, tmp_path)
    cfg, records, expected = _eval_setup(tmp_path)
    metrics = evaluate(cfg, 100, records, expected, tmp_path / "code", decode_s=12.0)
    assert metrics["val/ami_dev/der"] == 18.5 and metrics["val/ami_dev/cpwer"] == 14.85
    assert metrics["val/inval/decode_s"] == 12.0 and metrics["val/inval/link_cpu_fallback"] == 0.0
    run = "inval-g1-s100"
    assert (tmp_path / "results" / run / "ami-dev/w0/details.raw.jsonl").is_file()
    lines = [json.loads(x) for x in (tmp_path / "out" / run / "per_session.jsonl").read_text().splitlines()]
    assert lines == [
        {
            "step": 100,
            "run": run,
            "dataset": "ami-dev",
            "session": "A",
            "der_c0_all": {"miss": 1.0},
            "der_c025_nooverlap": None,
            "text": {"length": 3},
        }
    ]
    assert json.loads((tmp_path / "out" / run / "metrics.json").read_text())["step"] == 100
    (link_cmd, link_env), (score_cmd, score_env) = calls
    assert link_cmd[link_cmd.index("--campplus") + 1] == cfg.campplus and "--thresholds" in link_cmd
    assert link_cmd[link_cmd.index("--thresholds") + 1] == "0.4" and link_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert score_cmd[:3] == ["nice", "-n", "19"] and score_cmd[3:5] == [cfg.scorer_python, cfg.scorer_script]
    assert score_cmd[5:7] == [run, "ami-dev"] and score_cmd[score_cmd.index("--threshold") + 1] == "0.4"
    assert score_env["CUDA_VISIBLE_DEVICES"] == "" and score_env["L1_CODE"] == str(tmp_path / "code")
    assert all(score_env[k] == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
    assert score_env["PYTHONPATH"].startswith(f"{tmp_path / 'code'}/plugins/vibevoice_asr/src")


def test_evaluate_link_falls_back_to_cpu(monkeypatch, tmp_path):
    from vibevoice_asr.moss.inval import evaluate

    calls = _fake_pipeline(monkeypatch, tmp_path, gpu_fails=True)
    cfg, records, expected = _eval_setup(tmp_path)
    metrics = evaluate(cfg, 0, records, expected, tmp_path, decode_s=1.0)
    assert metrics["val/inval/link_cpu_fallback"] == 1.0
    devices = [c[c.index("--device") + 1] for c, _ in calls if "--device" in c]
    assert devices == ["cuda", "cpu"] and calls[1][1]["CUDA_VISIBLE_DEVICES"] == ""


def test_evaluate_scorer_failure_propagates(monkeypatch, tmp_path):
    import subprocess

    from vibevoice_asr.moss.inval import evaluate

    _fake_pipeline(monkeypatch, tmp_path, score_fails=True)
    cfg, records, expected = _eval_setup(tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        evaluate(cfg, 0, records, expected, tmp_path, decode_s=1.0)
    assert not (tmp_path / "out" / "inval-g1-s000" / "metrics.json").exists()
