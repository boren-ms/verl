"""Exercise atomic shards and restart guards without importing the GPU runtime."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

SOURCE = Path(__file__).parents[1] / "src/recipe/phimm/tools/batch_infer_score.py"
SPEC = importlib.util.spec_from_file_location("batch_infer_score", SOURCE)
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


def test_config_accepts_dataset_yaml():
    root = Path(__file__).resolve().parents[3]
    config_directory = SOURCE.parent.parent / "config"
    with initialize_config_dir(config_dir=str(config_directory.resolve()), version_base=None):
        config = compose(
            config_name="batch_infer_score",
            overrides=[f"hydra.searchpath=[file://{root}/verl/trainer/config]"],
        )
    config.data.val_data = [{"dataset_name": "jsonl"}]
    assert config.data.train_data[0].dataset_name == "jsonl"
    assert config.actor_rollout_ref.model.lora_rank == 0


def rows(start, end):
    return [
        dict(sample_id=index, raw="TXT hello", cleaned="hello", ref="hello", scores={"wer": 0})
        for index in range(start, end)
    ]


def test_shard_ranges():
    assert batch.shard_ranges(64, 16) == [(0, 16), (16, 32), (32, 48), (48, 64)]
    assert batch.shard_ranges(17, 16) == [(0, 16), (16, 17)]
    assert batch.shard_ranges(0, 16) == []
    with pytest.raises(ValueError):
        batch.shard_ranges(10, 0)


@pytest.mark.parametrize("files", ["data.parquet", ["data.parquet", "more.parquet"]])
def test_parquet_paths_and_limit(monkeypatch, files):
    dataset = Mock()
    dataset.__len__ = Mock(return_value=20)
    loader = Mock(return_value=dataset)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=loader))
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.dataset", SimpleNamespace(ASRDataset=Mock()))
    config = OmegaConf.create(dict(batch=dict(parquet_files=files, dataset_yaml=None, limit=7)))
    assert batch.load_rows(config) == dataset.select.return_value
    loader.assert_called_once_with("parquet", data_files=files, split="train")
    dataset.select.assert_called_once_with(range(7))


def test_atomic_publish_and_resume(tmp_path):
    path = tmp_path / "part-000000.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text('{"sample_id":0}\n')
    assert not batch.complete_shard(path, 0, 16)
    batch.atomic_jsonl(path, rows(0, 16))
    assert not temporary.exists()
    assert batch.complete_shard(path, 0, 16)
    assert not batch.complete_shard(path, 1, 17)
    assert not batch.complete_shard(path, 0, 17)


def test_jsonl_accepts_evaluation_numeric_values(tmp_path):
    path = tmp_path / "scores.jsonl"
    batch.atomic_jsonl(path, [dict(score=SimpleNamespace(tolist=lambda: 0.5), raw="中文")])
    assert json.loads(path.read_text(encoding="utf-8")) == dict(score=0.5, raw="中文")


@pytest.mark.parametrize("content", ['{"sample_id":', "null\n", '"text"\n', "{}\n"])
def test_corrupt_shard_is_recomputed(tmp_path, content):
    path = tmp_path / "part-000000.jsonl"
    path.write_text(content)
    assert not batch.complete_shard(path, 0, 1)
    batch.atomic_jsonl(path, rows(0, 1))
    assert batch.complete_shard(path, 0, 1)


def test_manifest_refuses_changed_config(tmp_path):
    manifest = dict(commit="base", config=dict(seed=0))
    batch.check_manifest(tmp_path, manifest)
    batch.check_manifest(tmp_path, json.loads(json.dumps(manifest)))
    with pytest.raises(ValueError, match="Manifest mismatch"):
        batch.check_manifest(tmp_path, dict(commit="base", config=dict(seed=1)))


def test_restart_ignores_process_local_dataset_fingerprint(tmp_path, monkeypatch):
    class Dataset(list):
        pass

    for name in ("recipe", "recipe.phimm", "recipe.phimm.main_asr_remax"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setattr(batch.subprocess, "check_output", lambda *args, **kwargs: "base\n")
    config = OmegaConf.create(dict(batch=dict(output_dir=str(tmp_path), concurrency=1, shard_size=16)))
    for fingerprint in ("first-process", "restarted-process"):
        dataset = Dataset()
        dataset._fingerprint = fingerprint
        monkeypatch.setattr(batch, "load_rows", lambda config, dataset=dataset: dataset)
        batch.main.__wrapped__(config)
    assert json.loads((tmp_path / "manifest.json").read_text())["dataset_size"] == 0
    dataset.append({})
    with pytest.raises(ValueError, match="Manifest mismatch"):
        batch.main.__wrapped__(config)


def test_existing_shard_requires_manifest(tmp_path):
    batch.atomic_jsonl(tmp_path / "part-000000.jsonl", rows(0, 1))
    with pytest.raises(ValueError, match="no manifest"):
        batch.check_manifest(tmp_path, {})


def test_failed_write_preserves_published_shard(tmp_path):
    path = tmp_path / "part-000000.jsonl"
    batch.atomic_jsonl(path, rows(0, 2))
    original = path.read_bytes()
    with pytest.raises(ValueError):
        batch.atomic_jsonl(path, [*rows(0, 1), dict(score=float("nan"))])
    assert path.read_bytes() == original
    assert batch.complete_shard(path, 0, 2)


def test_restart_only_recomputes_unfinished_shards(tmp_path):
    intervals = batch.shard_ranges(64, 16)
    for shard, (start, end) in enumerate(intervals[:2]):
        batch.atomic_jsonl(tmp_path / f"part-{shard:06d}.jsonl", rows(start, end))
    completed = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.glob("*.jsonl")}
    (tmp_path / "part-000002.jsonl.tmp").write_text('{"sample_id":32}')
    for shard, (start, end) in enumerate(intervals):
        path = tmp_path / f"part-{shard:06d}.jsonl"
        if not batch.complete_shard(path, start, end):
            batch.atomic_jsonl(path, rows(start, end))
    assert all(
        (tmp_path / name).read_bytes() == data and (tmp_path / name).stat().st_mtime_ns == modified
        for name, (data, modified) in completed.items()
    )
    actual = [json.loads(line) for path in sorted(tmp_path.glob("*.jsonl")) for line in path.read_text().splitlines()]
    assert actual == rows(0, 64)
