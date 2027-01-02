# Copyright 2027 Bo Ren
# SPDX-License-Identifier: Apache-2.0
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
"""CPU contracts for D4 production cleaning, data pairing, real SFT loading and export."""

import ast
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_sft import AudioProcessor, Tokenizer

from recipe.phimm.sft.dataset import ASRSFTDataset
from recipe.phimm.sft.trainer_ray import ASRSFTTrainerRay
from recipe.phimm.tools import spgi_d4 as d4
from recipe.phimm.tools import spgi_d4_clean as cleaner
from recipe.phimm.tools.batch_infer_score import input_digest, load_rows

CONTRACT = json.loads((Path(__file__).parent / "fixtures/spgi_d4_clean_contract.json").read_text())


def config(arm="s0", overrides=()):
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(d4.CONFIG / "v2611_dev/sft"), version_base=None):
        cfg = compose(config_name=f"sft_d2400_spgi_deadlock_d4_{arm}_20", overrides=list(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def test_cleaner_production_ast_contract():
    tree = ast.parse(Path(cleaner.__file__).read_text())
    pure = ast.Module(
        body=[node for node in tree.body if not isinstance(node, ast.Import | ast.ImportFrom | ast.Expr)],
        type_ignores=[],
    )
    # Frozen from the exact production pure-function AST and final clean_v3 KEEP_DOUBLE.
    # Python 3.12 adds an empty type_params field; the frozen contract was serialized with 3.11.
    normalized = ast.dump(pure, include_attributes=False).replace(", type_params=[]", "")
    assert hashlib.sha256(normalized.encode()).hexdigest() == CONTRACT["pure_ast_sha256"]


@pytest.mark.parametrize("original,expected", CONTRACT["original_cases"])
def test_original_eight_cleaner_cases(original, expected):
    assert cleaner.clean_v4(original) == (expected, False, {})
    assert not any(cleaner._surface_audit(original, expected).values())


@pytest.mark.parametrize(
    "original",
    [
        "I think that that is true and we had had enough.",
        "Do you know what I mean?",
        "Done. Done.",
        "Q3 Q3 was 10% 10%.",
        "Uh, uh, um, um, er, er.",
        "As many of you know, revenue grew.",
        "invest in, in order to grow",
        "You know, we grew.",
        "",
        "  ",
        "It was very very good, bye bye.",
    ],
)
def test_cleaner_boundary_controls(original):
    assert cleaner.clean_v4(original)[0] == original


def test_cleaner_guard_reverts_surface_change():
    # Deleting a repeated capitalized start would expose lowercase; production guard reverts it.
    text = "You know, we grew."
    assert cleaner.clean_v4(text)[0] == text
    assert cleaner._surface_audit("X.", "x")["period_changed"] == 1
    text = "you know,"
    output, reverted, reasons = cleaner.clean_v4(text)
    assert output == text and reverted and reasons["empty_after_clean"]


def source_rows(size=1100):
    rows = {}
    for source in d4.SOURCES:
        family = source.rsplit("_", 1)[0]
        rows[source] = [
            {
                "id": f"{family}-{i}",
                "audio_path": [f"/{family}/{i}.wav#0%:100%"],
                "audio_length": 1.0,
                "text": "Reference",
            }
            for i in range(size)
        ]
        if family == "fisher":
            for i, row in enumerate(rows[source]):
                row["audio_path"] = [f"/{family}/{i}.audio!17:9599290#0.28:20.05"]
                row["audio_length"] = 19.77
        if source.endswith("sc23"):
            for row in rows[source]:
                path = row["audio_path"][0]
                if family != "fisher":
                    path = path.rsplit("#", 1)[0]
                row["audio_path"] = [path + "#0%:40%", path + "#40%:100%"]
    return rows


def test_balanced_dedup_eval_exclusion_and_reproducibility():
    sources = source_rows()
    evaluation = [
        {"audio_path": "/earnings_org/other.wav", "id": "earnings-1"},
        {"audio_path": "/fisher/2.audio!17:9599290#1:2", "extra_info": {"id": "other-id"}},
    ]
    selected, stats = d4.sample_candidates(sources, evaluation)
    assert Counter(row["source"] for row in selected) == dict.fromkeys(d4.SOURCES, 500)
    assert len({next(iter(d4.canonical_paths(row))) for row in selected}) == 3000
    assert len({row["audio_id"] for row in selected}) == 3000
    assert not any(row["audio_id"] in {"earnings-1", "fisher-2"} for row in selected)
    assert stats["eval_overlap"] == 4
    assert (
        d4.sample_candidates({key: list(reversed(value)) for key, value in sources.items()}, evaluation)[0] == selected
    )
    assert d4.sample_candidates(sources, evaluation, seed=43)[0] != selected


def test_candidate_rejections_and_shortage():
    rows = source_rows()
    for source in rows:
        rows[source][0]["audio_length"] = float("nan")
        rows[source][1]["audio_length"] = 31
        rows[source][2]["audio_path"] = ["/first", "/second"]
        rows[source][3]["text"] = ""
    _, stats = d4.sample_candidates(rows, [])
    assert stats["ineligible"] == 24
    with pytest.raises(ValueError, match="Insufficient"):
        d4.sample_candidates(source_rows(size=10), [])
    with pytest.raises(ValueError, match="30 seconds"):
        d4.sample_candidates(rows, [], max_duration=31)
    with pytest.raises(ValueError, match="partition"):
        d4.single_audio({"audio_path": ["/a#0%:30%", "/a#40%:100%"]})


@pytest.mark.parametrize(
    "inner_source,boundary", [("file.wav", "50"), ("archive.audio!17:9599290#0.28:20.05", "27.9446083435")]
)
def test_sc23_collapse_preserves_complete_inner_source(inner_source, boundary):
    paths = [inner_source + f"#0%:{boundary}%", inner_source + f"#{boundary}%:100%"]
    assert d4.single_audio({"audio_path": paths}) == inner_source
    assert d4.single_audio({"audio_path": [inner_source]}) == inner_source


def test_sc23_nested_collapse_loads_exact_original_waveform(tmp_path):
    from recipe.phimm.utils.audio import load_audio

    recording = tmp_path / "recording.wav"
    sf.write(recording, np.linspace(-0.5, 0.5, 160000, dtype=np.float32), 16000, subtype="FLOAT")
    original = f"{recording}#2:4"
    collapsed = d4.single_audio({"audio_path": [original + "#0%:40%", original + "#40%:100%"]})
    expected, expected_rate = load_audio({"audio_path": original})
    actual, actual_rate = load_audio({"audio_path": collapsed})
    assert collapsed == original
    assert actual_rate == expected_rate == 16000
    assert len(actual) == 32000 and len(actual) / actual_rate == 2.0
    np.testing.assert_array_equal(actual, expected)


def test_sc23_rejects_different_inner_ranges_with_same_dedup_key():
    paths = ["recording.wav#2:4#0%:50%", "recording.wav#5:7#50%:100%"]
    assert d4.canonical_paths({"audio_path": paths}) == {"recording.wav"}
    with pytest.raises(ValueError, match="same inner audio source"):
        d4.single_audio({"audio_path": paths})


@pytest.fixture(scope="module")
def synthetic():
    candidates = [
        {
            "audio_id": str(i),
            "audio_path": f"/audio/{i}.wav",
            "duration": 1.0,
            "source": d4.SOURCES[i % 6],
            "reference": "Reference",
            "original_audio_path": f"/audio/{i}.wav",
        }
        for i in range(1280)
    ]
    tasks = d4.inference_tasks(candidates)
    generations = []
    for index, task in enumerate(tasks):
        style = d4.STYLES[index % 2]
        body = (
            f"We are, you know, growing at sample {index // 2}."
            if index // 2 < 960
            else f"We are growing at sample {index // 2}."
        )
        generations.append(
            {
                "sample_id": index,
                "source_id": task["extra_info"]["id"],
                "data_source": task["data_source"],
                "audio_path": task["audio_path"],
                "raw": d4.get_task_output(style, "English", text=body),
                "finish_reasons": ["stop"],
            }
        )
    return candidates, generations


@pytest.fixture(scope="module")
def paired(synthetic):
    return d4.build_pairs(*synthetic, lambda row: None)


def test_manifest_single_factor_and_all_twenty_batches(paired):
    s0, s1, stats = paired
    assert len(s0) == len(s1) == 2560
    assert stats["eligible"] == {"True": 960, "False": 320}
    assert sum(a != b for a, b in zip(s0, s1, strict=True)) == 960
    for batch in range(20):
        rows = s0[batch * 128 : (batch + 1) * 128]
        assert [row["style"] for row in rows] == ["display", "verb"] * 64
        assert len({row["audio_id"] for row in rows}) == 64
        assert sum(row["triggered"] for row in rows[::2]) == 48
    for before, after in zip(s0, s1, strict=True):
        assert before["prompt"] == after["prompt"]
        if before["style"] == "verb" or not before["triggered"]:
            assert json.dumps(before, sort_keys=True).encode() == json.dumps(after, sort_keys=True).encode()
    d4.validate_pairs(s0, s1)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "identity", "empty", "header", "loop", "length", "budget"])
def test_bad_greedy_fails_closed(synthetic, problem):
    candidates, original = synthetic
    results = copy.deepcopy(original)
    validate = lambda row: None
    if problem == "missing":
        results.pop()
    elif problem == "duplicate":
        results.append(results[0])
    elif problem == "identity":
        results[0]["source_id"] = "wrong"
    elif problem == "budget":

        def validate(row):
            raise ValueError("ASR SFT row 0 has 8193 tokens")
    else:
        if problem == "length":
            results[0]["finish_reasons"] = ["length"]
        else:
            body = {"empty": "", "header": "<VERBATIM>\nwrong", "loop": "word " * 100}[problem]
            results[0]["raw"] = d4.get_task_output("display", "English", text=body)
    with pytest.raises(ValueError):
        d4.build_pairs(candidates, results, validate)


def test_insufficient_pair_quota_explains_safe_pool_expansion(synthetic):
    candidates, results = synthetic
    with pytest.raises(ValueError, match="candidates --count") as error:
        d4.build_pairs(candidates[:-1], results[:-2], lambda row: None)
    assert "须为 6 的倍数" in str(error.value)
    assert "重新运行 greedy" in str(error.value)
    assert "不要放宽 guard 或重复补样" in str(error.value)


def test_pair_validator_rejects_metadata_and_target_changes(paired):
    s0, s1, _ = paired
    for key in ("prompt", "audio_path"):
        bad = copy.deepcopy(s1)
        bad[1][key] = "changed"
        with pytest.raises(ValueError, match="metadata"):
            d4.validate_pairs(s0, bad)
    bad = copy.deepcopy(s1)
    bad[1]["reward_model"]["gt_output"] += " verb drift"
    with pytest.raises(ValueError, match="target difference"):
        d4.validate_pairs(s0, bad)


def test_real_batch_tool_keeps_independent_style_prompts(tmp_path, synthetic):
    from datasets import Dataset

    candidates, _ = synthetic
    tasks = d4.inference_tasks(candidates[:3])
    path = tmp_path / "tasks.parquet"
    Dataset.from_list(tasks).to_parquet(str(path))
    cfg = OmegaConf.create(
        {
            "batch": {"parquet_files": [str(path)], "dataset_yaml": None, "limit": -1},
            "data": {"prompt_key": "prompt"},
        }
    )
    rows = load_rows(cfg)
    assert rows.groups == [[0], [1], [2], [3], [4], [5]]
    for i, task in enumerate(tasks):
        assert rows[i]["prompt"] == task["prompt"]
        assert rows[i]["audio_path"] == task["audio_path"]
        for field in ("source", "audio_id", "duration", "style"):
            assert rows[i][field] == task[field]
    assert len(input_digest(rows)) == 64


def test_real_dataset_and_real_ray_sampler_all_batches(tmp_path, paired):
    s0, s1, _ = copy.deepcopy(paired)
    # Real small audio files; preserve distinct underlying paths and row identity.
    for row in s0 + s1:
        path = tmp_path / f"{row['audio_id']}.wav"
        row["audio_path"] = str(path)
        if not path.exists():
            sf.write(path, np.zeros(160, dtype=np.float32), 16000)
    datasets = []
    for arm, rows in (("s0", s0), ("s1", s1)):
        path = tmp_path / f"{arm}.jsonl"
        d4.write_jsonl(path, rows)
        cfg = config(arm, [f"data.train_files={path}", "data.num_workers=0"])
        ds = ASRSFTDataset(cfg.data.train_files, Tokenizer(), cfg.data, AudioProcessor())
        assert len(ds) == 2560
        for i, row in enumerate(ds.ds):
            assert row["style"] == rows[i]["style"]
            assert row["prompt"] == rows[i]["prompt"]
            assert row["reward_model"]["gt_output"] == rows[i]["reward_model"]["gt_output"]
        trainer = ASRSFTTrainerRay.__new__(ASRSFTTrainerRay)
        trainer.config, trainer.optimizer_config = cfg, SimpleNamespace()
        trainer.train_dataset, trainer.val_dataset = ds, None
        trainer._build_dataloader()
        assert trainer.total_training_steps == 20
        assert list(trainer.train_sampler) == list(range(2560))
        # Iterate the actual wrapper/base dataloaders, including the first 2 exact global batches.
        encoded = []
        for batch_index, batch in enumerate(trainer.train_dataloader):
            batch_samples = list(zip(batch["input_ids"].unbind(), batch["loss_mask"].unbind(), strict=True))
            assert len(batch_samples) == 128
            for offset, (ids, mask) in enumerate(batch_samples):
                row = rows[batch_index * 128 + offset]
                target = bytes(ids[mask.bool()].tolist()).decode()
                assert target == row["reward_model"]["gt_output"] + "<eot>\n"
                assert mask[0] == 0 and mask[-1] == 1
                encoded.append((ids[~mask.bool()], ids[mask.bool()]))
        assert len(encoded) == 2560
        datasets.append((ds, encoded))
    for i, ((p0, t0), (p1, t1)) in enumerate(zip(datasets[0][1], datasets[1][1], strict=True)):
        assert torch.equal(p0, p1)
        assert torch.equal(t0, t1) == (s0[i]["style"] != "display" or not s0[i]["triggered"])
    ds = datasets[0][0]
    ds.config.max_length = 1
    with pytest.raises(ValueError, match="tokens"):
        ds[0]
    validator = d4.sft_validator("unused", tokenizer=Tokenizer(), processor=AudioProcessor())
    validator(s0[0])
    bad = copy.deepcopy(s0[0])
    bad["reward_model"]["gt_output"] = "x" * 8192
    with pytest.raises(ValueError, match="tokens"):
        validator(bad)
    proc = AudioProcessor()
    original_template = proc.apply_chat_template
    proc.apply_chat_template = lambda *a, **kw: (
        original_template(*a, **kw) if kw["add_generation_prompt"] else "invalid-prefix"
    )
    with pytest.raises(ValueError, match="changes the prompt"):
        d4.sft_validator("unused", tokenizer=Tokenizer(), processor=proc)(s0[0])


def test_hydra_full_resolve_single_factor():
    configs = [OmegaConf.to_container(config(arm), resolve=True, throw_on_missing=True) for arm in ("s0", "s1")]
    for cfg in configs:
        assert cfg["model"]["path"] == d4.D2400
        assert (cfg["model"]["lora_rank"], cfg["model"]["lora_alpha"]) == (320, 640)
        speed = OmegaConf.load(d4.CONFIG / "v2611_dev/opt_speed.yaml")
        assert cfg["model"]["target_modules"] == speed.actor_rollout_ref.model.target_modules
        assert "in_proj_qkv" not in cfg["model"]["target_modules"]
        assert cfg["data"]["shuffle"] is False and cfg["data"]["mix"] is None
        assert cfg["data"]["train_batch_size"] == 128 and cfg["data"]["max_length"] == 8192
        assert cfg["data"]["micro_batch_size_per_gpu"] == 4
        assert cfg["trainer"]["nnodes"] == 1 and cfg["trainer"]["n_gpus_per_node"] == 8
        assert cfg["trainer"]["total_training_steps"] == cfg["trainer"]["save_freq"] == 20
        assert cfg["optim"]["lr"] == 6e-7 and cfg["optim"]["lr_warmup_steps"] == 0
        cfg["trainer"]["experiment_name"] = "normalized"
        for key in ("default_hdfs_dir", "default_local_dir"):
            cfg["trainer"][key] = "normalized-output"
        cfg["data"]["train_files"] = "normalized-manifest"
        cfg["data"]["train_data"][0]["jsonl_paths"] = "normalized-manifest"
    assert configs[0] == configs[1]


def test_generic_converter_native_sft_root_and_historical_bf16(tmp_path):
    root = Path(__file__).resolve().parents[3]
    converter = root / "plugins/qwen35_audio/src/hf_qwen35_audio/convert_verl_to_pt.py"
    spec = importlib.util.spec_from_file_location("d4_converter", converter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    original = {
        f"{prefix}.base_layer.weight": torch.ones(2, 2),
        f"{prefix}.lora_A.default.weight": torch.tensor([[0.123456, 0.234567]]),
        f"{prefix}.lora_B.default.weight": torch.tensor([[0.345678], [0.456789]]),
    }
    checkpoint = tmp_path / "global_step_20"
    checkpoint.mkdir()
    shard = checkpoint / "model_world_size_1_rank_0.pt"
    torch.save(original, shard)
    assert module._resolve_actor_dir(str(checkpoint)) == str(checkpoint)
    assert module._list_shards(str(checkpoint)) == [(1, 0, str(shard))]
    merged = module._load_and_merge([str(shard)])
    assert all(t.dtype == torch.bfloat16 for t in merged.values())
    # The default deliberately casts adapters before merge, matching historical A1/A2.
    assert torch.equal(
        merged[f"{prefix}.lora_A.default.weight"], original[f"{prefix}.lora_A.default.weight"].bfloat16()
    )
    assert module._merge_lora_adapters(merged, scaling=640 / 320) == 1
    assert not any("lora_" in key for key in merged)
    output = tmp_path / "lora_merged_model_states.pt"
    subprocess.run(
        [
            sys.executable,
            str(converter),
            "--input",
            str(checkpoint),
            "--output",
            str(output),
            "--match-lora-merged",
            "--lora-alpha",
            "640",
            "--lora-rank",
            "320",
            "--workers",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exported = torch.load(output, map_location="cpu", weights_only=False)
    assert exported and all(tensor.dtype == torch.bfloat16 for tensor in exported.values())
    assert not any("lora_" in key for key in exported)


def test_cpu_cli_artifacts_and_greedy_provenance(tmp_path, monkeypatch):
    from datasets import Dataset

    source_config = tmp_path / "config/data/train_data/offline_audio/split"
    source_config.mkdir(parents=True)
    for source, rows in source_rows().items():
        path = tmp_path / f"{source}.jsonl"
        d4.write_jsonl(path, rows)
        OmegaConf.save(OmegaConf.create([{"jsonl_paths": str(path)}]), source_config / f"{source}.yaml")
    monkeypatch.setattr(d4, "CONFIG", tmp_path / "config")
    evaluation = tmp_path / "evaluation.jsonl"
    d4.write_jsonl(evaluation, [{"audio_path": "/eval.wav", "id": "evaluation"}])
    candidate_dir = tmp_path / "candidates"
    d4.main(["candidates", "--eval-manifest", str(evaluation), "--output-dir", str(candidate_dir)])
    stats = d4.verify_candidates(candidate_dir)
    assert len(stats["input_sha256"]) == 7
    tasks_path = candidate_dir / "tasks.parquet"
    tasks = Dataset.from_parquet(str(tasks_path)).to_list()
    assert len(tasks) == 6000
    assert len((candidate_dir / "SHA256SUMS").read_text().splitlines()) == 3
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": d4.D2400, "lora_rank": 0},
                "rollout": {
                    "n": 1,
                    "seed": 42,
                    "val_kwargs": {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
                },
            },
            "batch": {"parquet_files": [str(tasks_path)], "dataset_yaml": None, "limit": -1, "shard_size": 256},
            "data": {"prompt_key": "prompt"},
        }
    )
    inference = tmp_path / "greedy"
    (inference / "generations").mkdir(parents=True)
    manifest = {
        "commit": "a" * 40,
        "dirty": False,
        "dataset_size": len(tasks),
        "config": OmegaConf.to_container(cfg),
        "data_sha256": input_digest(load_rows(cfg)),
    }
    manifest_path = inference / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assert d4.verify_inference_manifest(inference, tasks_path) == manifest
    with pytest.raises(ValueError, match="provenance"):
        d4.verify_inference_manifest(inference, tasks_path, seed=43)
    wrong_input = copy.deepcopy(manifest)
    wrong_input["config"]["batch"]["parquet_files"] = ["/different/tasks.parquet"]
    manifest_path.write_text(json.dumps(wrong_input))
    with pytest.raises(ValueError, match="exact candidate"):
        d4.verify_inference_manifest(inference, tasks_path)
    manifest_path.write_text(json.dumps(manifest))
    results = []
    for index, task in enumerate(tasks):
        body = "We are, you know, growing." if index // 2 < 1000 else "We are growing."
        results.append(
            {
                "sample_id": index,
                "source_id": task["extra_info"]["id"],
                "data_source": task["data_source"],
                "audio_path": task["audio_path"],
                "raw": d4.get_task_output(d4.STYLES[index % 2], "English", text=body),
                "finish_reasons": ["stop"],
                "cleaned": body,
                "ref": "Reference",
                "scores": {},
            }
        )
    from recipe.phimm.tools.batch_infer_score import OutputStore, shard_ranges

    for shard, (start, end) in enumerate(shard_ranges(len(tasks), 256)):
        path = inference / "generations" / f"part-{shard:06d}.jsonl"
        d4.write_jsonl(path, results[start:end])
        path.with_suffix(".complete.json").write_text(json.dumps(OutputStore.record(None, path, start, end)))
    monkeypatch.setattr(d4, "sft_validator", lambda model: lambda row: None)
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "tokenizer_config.json").write_text("{}")
    paired_dir = tmp_path / "paired"
    args = [
        "paired",
        "--candidates-dir",
        str(candidate_dir),
        "--inference-dir",
        str(inference),
        "--processor-path",
        str(processor),
        "--output-dir",
        str(paired_dir),
    ]
    d4.main(args)
    s0 = list(d4.read_jsonl(paired_dir / "s0.jsonl", {}))
    s1 = list(d4.read_jsonl(paired_dir / "s1.jsonl", {}))
    d4.validate_pairs(s0, s1)
    assert len((paired_dir / "SHA256SUMS").read_text().splitlines()) == 3
    with pytest.raises(FileExistsError):
        d4.main(args)
    manifest["config"]["actor_rollout_ref"]["model"]["path"] = "/wrong-model"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provenance"):
        d4.verify_inference_manifest(inference, tasks_path)
    (candidate_dir / "candidates.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        d4.verify_candidates(candidate_dir)
