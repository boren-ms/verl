"""Exercise atomic shards and restart guards without importing the GPU runtime."""

import ast
import asyncio
import importlib.util
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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


@pytest.mark.parametrize(
    "name,source,limit,shard_size,concurrency,gpus,max_num_seqs",
    [
        ("librispeech_test_clean64", "ls_clean", 64, 16, 2, 2, 1),
        ("fisher_org_full", "fisher_org", -1, 256, 64, 8, 32),
        ("earnings22_u2_parent", "earnings22_u2", -1, 1, 2, 2, 1),
    ],
)
def test_archived_run_configs(monkeypatch, name, source, limit, shard_size, concurrency, gpus, max_num_seqs):
    root = Path(__file__).resolve().parents[3]
    config_directory = SOURCE.parent.parent / "config"
    monkeypatch.delenv("BATCH_EARNINGS22_PARENT_JSONL", raising=False)
    registered = not OmegaConf.has_resolver("eval")
    if registered:
        OmegaConf.register_new_resolver("eval", eval)
    try:
        with initialize_config_dir(config_dir=str(config_directory.resolve()), version_base=None):
            config = compose(
                config_name=f"batch_infer_score/{name}",
                overrides=[f"hydra.searchpath=[file://{root}/verl/trainer/config]"],
            )
        if config.batch.dataset_yaml:
            config.data.val_data = OmegaConf.load(root / config.batch.dataset_yaml)
        resolved = OmegaConf.to_container(config, resolve=True)
    finally:
        if registered:
            OmegaConf.clear_resolver("eval")
    assert resolved["batch"] == dict(
        dataset_yaml=config.batch.dataset_yaml,
        parquet_files=None,
        output_dir=config.batch.output_dir,
        limit=limit,
        shard_size=shard_size,
        concurrency=concurrency,
        score_reference=False,
        reference_only_from=None,
        reference_only_nonstandard=False,
    )
    assert resolved["data"]["val_data"][0]["post_process"]["add_field"]["fields"]["data_source"] == source
    assert resolved["reward_map"][source] == "val_openasr_en"
    assert resolved["trainer"]["n_gpus_per_node"] == gpus
    rollout = resolved["actor_rollout_ref"]["rollout"]
    assert rollout["max_num_seqs"] == max_num_seqs
    assert rollout["seed"] == 0
    assert rollout["tensor_model_parallel_size"] == 1
    assert rollout["val_kwargs"] == dict(
        _target_="verl.workers.config.SamplingConfig", top_k=-1, top_p=1.0, temperature=0.0, n=1, do_sample=False
    )
    assert resolved["actor_rollout_ref"]["model"]["path"].endswith(
        "fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/"
    )
    assert resolved["ray_kwargs"]["ray_init"]["address"] == "auto"
    if source == "earnings22_u2":
        assert resolved["data"]["max_model_length"] == rollout["max_num_batched_tokens"] == 1792
        assert rollout["prompt_length"] == 1024
        assert resolved["distillation"]["teacher_models"]["teacher_model"]["inference"]["prompt_length"] == 1024
        assert resolved["data"]["val_max_samples"] == -1
        assert resolved["data"]["val_data"][0]["jsonl_paths"].endswith("/earnings22-parent.jsonl")
        assert resolved["asr"]["context_aware"]["enable"] is False
        assert resolved["asr"]["context_aware"]["validation_source"] is None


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


@pytest.fixture(params=["local", "azure"])
def remote_output(tmp_path, monkeypatch, request):
    remote = tmp_path / "blob"
    local = tmp_path / "staging"
    remote.mkdir()
    (remote / "generations").mkdir()
    local.mkdir()

    def resolve(path):
        return (
            remote / path.removeprefix("az://account/container/output/")
            if str(path).startswith("az://")
            else Path(path)
        )

    def copy(source, destination, overwrite=False):
        shutil.copyfile(resolve(source), resolve(destination))

    storage = SimpleNamespace(
        glob=lambda pattern: (
            f"az://account/container/output/{path.relative_to(remote)}"
            for path in resolve(pattern).parent.glob(resolve(pattern).name)
        ),
        copy=copy,
        exists=lambda path: resolve(path).exists(),
        remove=lambda path: resolve(path).unlink(),
    )
    monkeypatch.setitem(sys.modules, "blobfile", storage)
    monkeypatch.setitem(
        sys.modules, "verl.utils.azure_io", SimpleNamespace(upload_path=lambda source, target: copy(source, target))
    )
    destination = "az://account/container/output/" if request.param == "azure" else str(remote)
    return batch.OutputStore(destination, local), remote / "generations"


def test_remote_manifest_guards(remote_output):
    output, remote = remote_output
    manifest = dict(commit="base", config=dict(seed=0))
    output.check_manifest(manifest)
    assert json.loads((remote.parent / "manifest.json").read_text()) == manifest
    output.files.add("manifest.json")
    output.check_manifest(manifest)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        output.check_manifest(dict(commit="changed"))
    (remote.parent / "manifest.json").unlink()
    output.files = {"part-000000.jsonl"}
    with pytest.raises(ValueError, match="no manifest"):
        output.check_manifest(manifest)


@pytest.mark.parametrize("failure", ["payload", "marker"])
def test_remote_interrupted_upload_is_not_complete(remote_output, failure):
    output, remote = remote_output
    path = output.directory / "part-000000.jsonl"
    batch.atomic_jsonl(path, rows(0, 2))
    output.publish(path, 0, 2)
    batch.atomic_jsonl(path, rows(0, 2))
    original_upload = output.upload

    def interrupt(source, target):
        if target.endswith(".jsonl" if failure == "payload" else ".complete.json"):
            (remote / Path(source).name).write_text("partial")
            raise OSError("upload interrupted")
        original_upload(source, target)

    output.upload = interrupt
    with pytest.raises(OSError, match="interrupted"):
        output.publish(path, 0, 2)
    output.files = {entry.name for entry in remote.iterdir()}
    assert not output.complete_shard(path, 0, 2)
    output.upload = original_upload
    batch.atomic_jsonl(path, rows(0, 2))
    output.publish(path, 0, 2)
    output.files = {entry.name for entry in remote.iterdir()}
    assert output.complete_shard(path, 0, 2)


@pytest.mark.parametrize("damage", ["missing_marker", "bad_hash", "bad_rows", "missing_payload"])
def test_remote_restart_only_publishes_unfinished(remote_output, monkeypatch, damage):
    output, remote = remote_output
    for shard, (start, end) in enumerate(batch.shard_ranges(6, 2)):
        path = output.directory / f"part-{shard:06d}.jsonl"
        batch.atomic_jsonl(path, rows(start, end))
        output.publish(path, start, end)
    if damage == "missing_marker":
        (remote / "part-000001.complete.json").unlink()
    elif damage == "missing_payload":
        (remote / "part-000001.jsonl").unlink()
    elif damage == "bad_hash":
        content = [{**rows(2, 3)[0], "raw": "changed"}, rows(3, 4)[0]]
        batch.atomic_jsonl(remote / "part-000001.jsonl", content)
    else:
        batch.atomic_jsonl(remote / "part-000001.jsonl", rows(2, 3))
    completed = {
        entry.name: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for entry in remote.iterdir()
        if "000001" not in entry.name
    }
    output.files = {entry.name for entry in remote.iterdir()}
    pending = [
        (shard, start, end, output.directory / f"part-{shard:06d}.jsonl")
        for shard, (start, end) in enumerate(batch.shard_ranges(6, 2))
        if not output.complete_shard(output.directory / f"part-{shard:06d}.jsonl", start, end)
    ]
    generate = AsyncMock(side_effect=lambda config, row, replica, model, index: rows(index, index + 1)[0])
    monkeypatch.setattr(batch, "generate_sample", generate)
    asyncio.run(
        batch.publish_shards(
            OmegaConf.create(dict(batch=dict(concurrency=2))), list(range(6)), pending, [0], None, output
        )
    )
    assert [call.args[-1] for call in generate.call_args_list] == [2, 3]
    assert all(
        (remote / name).read_bytes() == value and (remote / name).stat().st_mtime_ns == modified
        for name, (value, modified) in completed.items()
    )
    output.files = {entry.name for entry in remote.iterdir()}
    assert output.complete_shard(output.directory / "part-000001.jsonl", 2, 4)


def test_remote_rejects_invalid_local_shard(remote_output):
    output, remote = remote_output
    path = output.directory / "part-000000.jsonl"
    batch.atomic_jsonl(path, rows(0, 1))
    with pytest.raises(ValueError, match="Invalid local shard"):
        output.publish(path, 0, 2)
    assert not list(remote.iterdir())


def test_output_tree_is_portable_to_local(remote_output, tmp_path):
    output, stored = remote_output
    manifest = dict(commit="base", config=dict(seed=0))
    output.check_manifest(manifest)
    path = output.directory / "part-000000.jsonl"
    batch.atomic_jsonl(path, rows(0, 2))
    output.publish(path, 0, 2)
    restored = tmp_path / "restored"
    shutil.copytree(stored.parent, restored)
    stage = tmp_path / "other-stage"
    stage.mkdir()
    local = batch.OutputStore(str(restored), stage)
    local.check_manifest(manifest)
    assert local.complete_shard(stage / path.name, 0, 2)
    assert (restored / "generations" / path.name).read_bytes() == (stored / path.name).read_bytes()
    shutil.rmtree(stored.parent)
    shutil.copytree(restored, stored.parent)
    azure_stage = tmp_path / "azure-stage"
    azure_stage.mkdir()
    azure = batch.OutputStore("az://account/container/output/", azure_stage)
    azure.check_manifest(manifest)
    assert azure.complete_shard(azure_stage / path.name, 0, 2)


def test_legacy_output_refused_without_modification(remote_output):
    output, stored = remote_output
    legacy = stored.parent / "part-000000.jsonl"
    batch.atomic_jsonl(legacy, rows(0, 2))
    original = legacy.read_bytes()
    with pytest.raises(ValueError, match="Legacy output layout"):
        output.check_manifest(dict(commit="base"))
    assert legacy.read_bytes() == original


def test_main_resumes_remote_and_local(remote_output, monkeypatch):
    output, stored = remote_output

    class Dataset(list):
        groups = [[0], [1]]

        @property
        def ds(self):
            return self

    dataset = Dataset(
        dict(data_source="test", audio_path=f"{index}.wav", reward_model=dict(ground_truth="hello"))
        for index in range(2)
    )
    for name in ("recipe", "recipe.phimm", "recipe.phimm.main_asr_remax"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setattr(batch, "code_revision", lambda: "base")
    monkeypatch.setattr(batch, "load_rows", lambda config: dataset)
    calls = []

    async def infer(config, dataset, pending, output):
        calls.append([shard for shard, _, _, _ in pending])
        for _, start, end, path in pending:
            batch.atomic_jsonl(path, rows(start, end))
            output.publish(path, start, end)

    monkeypatch.setattr(batch, "infer", infer)
    config = OmegaConf.create(dict(batch=dict(output_dir=output.destination, concurrency=1, shard_size=1)))
    batch.main.__wrapped__(config)
    (stored / "part-000001.complete.json").unlink()
    batch.main.__wrapped__(config)
    batch.main.__wrapped__(config)
    assert calls == [[0, 1], [1]]


@pytest.mark.parametrize("files", ["data.parquet", ["data.parquet", "more.parquet"]])
def test_parquet_paths_and_limit(monkeypatch, files):
    dataset = Mock()
    dataset.__len__ = Mock(return_value=20)
    loader = Mock(return_value=dataset)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=loader))
    monkeypatch.setitem(
        sys.modules,
        "recipe.phimm.agentic.dataset",
        SimpleNamespace(ASRDataset=type("Dataset", (), {}), group_validation_rows=Mock(return_value=[[0]])),
    )
    config = OmegaConf.create(
        dict(batch=dict(parquet_files=files, dataset_yaml=None, limit=7), data=dict(prompt_key="prompt"))
    )
    assert batch.load_rows(config).ds == dataset.select.return_value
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
        groups = []

        @property
        def ds(self):
            return self

    for name in ("recipe", "recipe.phimm", "recipe.phimm.main_asr_remax"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setattr(batch, "code_revision", lambda: "base")
    config = OmegaConf.create(dict(batch=dict(output_dir=str(tmp_path), concurrency=1, shard_size=16)))
    for fingerprint in ("first-process", "restarted-process"):
        dataset = Dataset()
        dataset._fingerprint = fingerprint
        monkeypatch.setattr(batch, "load_rows", lambda config, dataset=dataset: dataset)
        batch.main.__wrapped__(config)
    assert json.loads((tmp_path / "manifest.json").read_text())["dataset_size"] == 0
    dataset.append(dict(data_source="test", audio_path="a.wav", reward_model=dict(ground_truth="ref")))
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


@pytest.fixture
def dataset_module(monkeypatch):
    source = SOURCE.parent.parent / "agentic/dataset.py"
    definitions = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in ("group_validation_rows", "ASRDataset")
    ]
    namespace = dict(Dataset=object, defaultdict=defaultdict)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    module = SimpleNamespace(**namespace)
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.dataset", module)
    return module


class PhysicalRows(list):
    def select(self, indices):
        return PhysicalRows(self[index] for index in indices)


def source_row(path, start=0):
    return dict(
        data_source="test",
        audio_path=path,
        prompt=[dict(role="user", content="transcribe")],
        reward_model=dict(ground_truth="parent reference"),
        extra_info=dict(parent_audio_path="parent.wav", seg_start=start),
    )


def test_parquet_groups_order_segments_and_preserve_parent_ref(monkeypatch, dataset_module):
    physical = PhysicalRows([source_row("parent.wav#second", 10), source_row("parent.wav#first", 0)])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock(return_value=physical)))
    config = OmegaConf.create(
        dict(batch=dict(parquet_files="p.parquet", dataset_yaml=None, limit=-1), data=dict(prompt_key="prompt"))
    )
    grouped = batch.load_rows(config)
    assert len(grouped) == 1
    assert grouped.groups == [[1, 0]]
    assert [segment["audio_path"] for segment in grouped[0]["asr_segments"]] == [
        "parent.wav#first",
        "parent.wav#second",
    ]
    assert grouped[0]["reward_model"]["ground_truth"] == "parent reference"


def test_yaml_returns_grouped_dataset_without_second_select(monkeypatch, tmp_path):
    grouped = object()
    constructor = Mock(return_value=grouped)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "recipe.phimm.agentic.dataset",
        SimpleNamespace(ASRDataset=constructor, group_validation_rows=Mock()),
    )
    yaml = tmp_path / "dataset.yaml"
    yaml.write_text("- dataset_name: jsonl\n")
    config = OmegaConf.create(
        dict(batch=dict(parquet_files=None, dataset_yaml=str(yaml), limit=7), data=dict(val_files="unused"))
    )
    assert batch.load_rows(config) is grouped
    assert constructor.call_args.kwargs == dict(max_samples=7)


def test_content_digest_detects_changed_reference(dataset_module):
    dataset = SimpleNamespace(ds=[source_row("a")], groups=[[0]])
    original = batch.input_digest(dataset)
    dataset.ds[0]["reward_model"]["ground_truth"] = "changed"
    assert batch.input_digest(dataset) != original


@pytest.mark.parametrize("dirty", [False, True])
def test_revision_uses_script_repository_and_rejects_dirty(monkeypatch, dirty):
    command = Mock(side_effect=[" M tracked.py\n" if dirty else "", "base\n"])
    monkeypatch.setattr(batch.subprocess, "check_output", command)
    if dirty:
        with pytest.raises(ValueError, match="Dirty"):
            batch.code_revision()
    else:
        assert batch.code_revision() == "base"
    assert command.call_args_list[0].args[0][:3] == ["git", "-C", str(SOURCE.resolve().parent)]


def test_generation_reuses_agent_raw_segments_scoring_and_adapter(monkeypatch):
    texts = ["English TXT first", "English TXT second"]
    remote = AsyncMock(return_value=SimpleNamespace(token_ids=[1]))
    replica = SimpleNamespace(server_handle=SimpleNamespace(generate=SimpleNamespace(remote=remote)))

    class Agent:
        def __init__(self, config, adapter, *args, **kwargs):
            self.adapter = adapter

        async def generate_segments(self, segments, params, *, validate):
            assert validate and params["temperature"] == 0
            assert "seed" not in params
            for segment in segments:
                await self.adapter.generate(segment["audio_path"], [1], params, [([0] * 16, 8)])
            return [], texts

    spec = importlib.util.spec_from_file_location("batch_details", SOURCE.parent.parent / "agentic/details.py")
    details = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(details)
    scorer = Mock(return_value=dict(score=1, n_segments=2))
    cleaner = Mock(return_value="cleaned first second")
    monkeypatch.setitem(
        sys.modules,
        "recipe.phimm.agentic.agent_loop",
        SimpleNamespace(ASRAgentLoop=Agent, DictConfigWrap=lambda config: config),
    )
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.dataset", SimpleNamespace(ASRDataset=object))
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.details", details)
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.scoring", SimpleNamespace(score_response=scorer))
    monkeypatch.setitem(sys.modules, "recipe.phimm.reward.asr_response", SimpleNamespace(get_hyp_text=cleaner))
    config = OmegaConf.create(
        dict(
            data=dict(version="v3"),
            actor_rollout_ref=dict(
                rollout=dict(val_kwargs=dict(temperature=0, top_p=1, top_k=-1), calculate_log_probs=False)
            ),
        )
    )
    model = SimpleNamespace(tokenizer=object(), processor=object(), hf_config=SimpleNamespace(model_type="test"))
    row = {**source_row("parent"), "asr_segments": [dict(audio_path="a"), dict(audio_path="b")]}
    result = asyncio.run(batch.generate_sample(config, row, replica, model, 5))
    assert result["raw"] is texts
    assert result["cleaned"] == "cleaned first second"
    assert result["audio_duration"] == 4
    assert result["audio_path"] == ["a", "b"]
    assert scorer.call_args.args[2] is texts
    assert scorer.call_args.kwargs["extra_info"]["n_segments"] == 2
    assert scorer.call_args.args[1]["reward_model"] == row["reward_model"]
    cleaner.assert_called_once_with(texts, version="v3")
    assert remote.await_count == 2
    assert set(remote.call_args.kwargs) == {"request_id", "prompt_ids", "sampling_params", "audio_data"}
    assert "reference_scores" not in result
    config.batch = dict(score_reference=True)
    with pytest.raises(RuntimeError, match="Reference scoring requires a single-segment row"):
        asyncio.run(batch.generate_sample(config, row, replica, model, 5))
    single = {**row, "asr_segments": row["asr_segments"][:1]}
    texts[:] = ["<src=English><tgt=English>\n<VERBATIM>\nhypothesis"]
    scorer.reset_mock()
    paired = asyncio.run(batch.generate_sample(config, single, replica, model, 5))
    assert scorer.call_count == 2
    greedy_call, reference_call = scorer.call_args_list
    assert greedy_call.args[2] is texts
    assert reference_call.args[2] == ["<src=English><tgt=English>\n<VERBATIM>\n" + row["reward_model"]["ground_truth"]]
    assert "greedy_reward" not in greedy_call.kwargs["extra_info"]
    assert reference_call.kwargs["extra_info"]["greedy_reward"] is paired["scores"]
    assert reference_call.kwargs["extra_info"]["n_segments"] == 1
    assert paired["reference_header_issues"] == []
    assert paired["reference_advantage"] == 0
    config.batch.score_reference = False
    remote.side_effect = ValueError("bad audio")
    with pytest.raises(RuntimeError, match=r"Sample 5 audio_path=.*a.*b.*bad audio"):
        asyncio.run(batch.generate_sample(config, row, replica, model, 5))


@pytest.mark.parametrize(
    "raw,header,issues",
    [
        ("<src=English><tgt=English>\n<VERBATIM>\nold", "<src=English><tgt=English>\n<VERBATIM>\n", []),
        (
            "<src=French><tgt=French>\n<VERBATIM>\nold",
            "<src=French><tgt=French>\n<VERBATIM>\n",
            ["unexpected_language_header"],
        ),
        ("<src=English><tgt=English>\nold", "<src=English><tgt=English>\n", ["nonstandard_verbatim_header"]),
        ("<VERBATIM>\nold", "<VERBATIM>\n", ["missing_language_header"]),
        ("old", "", ["missing_language_header", "nonstandard_verbatim_header"]),
    ],
)
def test_reference_keeps_original_header_and_reference(raw, header, issues):
    reference = "  Original Ref [noise].\n"
    response, actual_header, actual_issues = batch.reference_response(raw, reference, "English")
    assert response == header + reference
    assert actual_header == header
    assert actual_issues == issues


@pytest.mark.parametrize("failure", [False, True])
def test_replica_assignment_once_and_failed_shard_not_published(tmp_path, monkeypatch, failure):
    batch.atomic_jsonl(tmp_path / "part-000000.jsonl", rows(0, 2))
    original = (tmp_path / "part-000000.jsonl").read_bytes()
    calls = []

    async def generate(config, row, replica, model, index):
        calls.append((replica, index))
        if failure and index == 4:
            raise RuntimeError("sample failed")
        await asyncio.sleep(0)
        return rows(index, index + 1)[0]

    monkeypatch.setattr(batch, "generate_sample", generate)
    pending = [
        (shard, start, end, tmp_path / f"part-{shard:06d}.jsonl")
        for shard, (start, end) in enumerate(batch.shard_ranges(10, 2))
        if shard != 0
    ]
    run = batch.publish_shards(
        OmegaConf.create(dict(batch=dict(concurrency=4))), list(range(10)), pending, [0, 1, 2], None
    )
    if failure:
        with pytest.raises(RuntimeError, match="sample failed"):
            asyncio.run(run)
        assert not (tmp_path / "part-000002.jsonl").exists()
    else:
        asyncio.run(run)
        assert Counter(index for _, index in calls) == Counter(range(2, 10))
        assert all(replica == (index // 2) % 3 for replica, index in calls)
        assert all(batch.complete_shard(path, start, end) for _, start, end, path in pending)
    assert (tmp_path / "part-000000.jsonl").read_bytes() == original


def test_shared_ray_environment_preserves_caller_paths(monkeypatch):
    spec = importlib.util.spec_from_file_location("batch_env", SOURCE.parent.parent / "utils/env.py")
    environment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(environment)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(environment, "EnvMgr", lambda: SimpleNamespace(envs=lambda: dict(DATA_PATH="default")))
    monkeypatch.setenv("VLLM_CUDART_SO_PATH", "/verified/libcudart.so")
    keys = ("DATA_PATH", "USER_HOME_PATH", "USER_DATA_PATH", "USER_OUTPUT_PATH")
    for key in keys:
        monkeypatch.setenv(key, f"/custom/{key}")
    config = OmegaConf.create({"ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"KEEP": "existing"}}}}})
    environment.prepare_ray_env(config)
    result = config.ray_kwargs.ray_init.runtime_env.env_vars
    assert result.KEEP == "existing"
    assert result.VLLM_CUDART_SO_PATH == "/verified/libcudart.so"
    assert all(result[key] == f"/custom/{key}" for key in keys)


def test_reference_keeps_all_repeated_headers():
    header = "<src=English><tgt=English>\n<src=English><tgt=English>\n<VERBATIM>\n"
    response, actual, issues = batch.reference_response(header + "old", "  New Ref! ", "English")
    assert response == header + "  New Ref! "
    assert actual == header
    assert issues == ["repeated_language_header"]
    header += "<READABLE>\n"
    assert batch.reference_response(header + "old", "ref", "English") == (
        header + "ref",
        header,
        ["repeated_language_header", "nonstandard_verbatim_header"],
    )


def test_reference_only_calls_training_scorer_with_saved_greedy(monkeypatch):
    header = "<src=English><tgt=English>\n<src=English><tgt=English>\n<VERBATIM>\n"
    row = dict(data_source="test", reward_model=dict(ground_truth="Ref"), extra_info=dict(language="English"))
    result = dict(sample_id=0, data_source="test", ref="Ref", raw=[header + "hyp"], scores=dict(score=0, word=0.5))
    scorer = Mock(return_value=dict(score=0.4))
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.details", SimpleNamespace(expand_segments=lambda row: [row]))
    monkeypatch.setitem(sys.modules, "recipe.phimm.agentic.scoring", SimpleNamespace(score_response=scorer))
    actual = batch.rescore_reference({}, row, result)
    assert scorer.call_args.args[2] == [header + "Ref"]
    assert scorer.call_args.kwargs["extra_info"]["greedy_reward"] == result["scores"]
    assert actual["reference_advantage"] == 0.4
    assert actual["reference_header_issues"] == ["repeated_language_header"]
    assert "reference_raw" not in result
    with pytest.raises(ValueError, match="does not match"):
        batch.rescore_reference({}, {**row, "data_source": "other"}, result)


@pytest.mark.parametrize("corrupt", [False, True])
def test_reference_only_shards_preserve_source_and_skip_normal(tmp_path, monkeypatch, corrupt):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    source = batch.OutputStore(str(source_dir), stage)
    path = stage / "part-000000.jsonl"
    saved = [
        dict(r, reference_header_issues=["repeated_language_header"] if r["sample_id"] == 1 else []) for r in rows(0, 2)
    ]
    batch.atomic_jsonl(path, saved)
    source.publish(path, 0, 2)
    original = (source_dir / "generations" / path.name).read_bytes()
    if corrupt:
        (source_dir / "generations" / path.name).write_text(original.decode().replace("raw", "bad"))
    dest = tmp_path / "dest"
    dest.mkdir()
    output = batch.OutputStore(str(dest), stage)
    scorer = Mock(side_effect=lambda config, row, result: dict(result, reference_advantage=0.8))
    monkeypatch.setattr(batch, "rescore_reference", scorer)
    config = OmegaConf.create(dict(batch=dict(concurrency=1, reference_only_nonstandard=True)))
    if corrupt:
        with pytest.raises(ValueError, match="Invalid reference source shard"):
            asyncio.run(batch.rescore_shards(config, [{}, {}], [(0, 0, 2, path)], source, output))
        scorer.assert_not_called()
    else:
        asyncio.run(batch.rescore_shards(config, [{}, {}], [(0, 0, 2, path)], source, output))
        assert scorer.call_count == 1
        result = [json.loads(line) for line in (dest / "generations" / path.name).read_text().splitlines()]
        assert result[0] == saved[0]
        assert result[1]["reference_advantage"] == 0.8
        assert (source_dir / "generations" / path.name).read_bytes() == original


def test_main_reference_only_never_calls_inference_and_checks_source(tmp_path, monkeypatch):
    class Dataset(list):
        groups = [[0], [1]]

        @property
        def ds(self):
            return self

    dataset = Dataset(
        dict(data_source="test", audio_path=f"{i}.wav", reward_model=dict(ground_truth="ref")) for i in range(2)
    )
    for name in ("recipe", "recipe.phimm", "recipe.phimm.main_asr_remax"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setattr(batch, "code_revision", lambda: "test")
    monkeypatch.setattr(batch, "load_rows", lambda config: dataset)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    source = batch.OutputStore(str(source_dir), stage)
    source.check_manifest(
        dict(
            config=dict(batch=dict(shard_size=2)), dataset_size=2, data_sha256=batch.input_digest(dataset), commit="old"
        )
    )
    path = stage / "part-000000.jsonl"
    batch.atomic_jsonl(path, rows(0, 2))
    source.publish(path, 0, 2)
    infer = AsyncMock(side_effect=AssertionError("GPU inference must not run"))
    monkeypatch.setattr(batch, "infer", infer)
    monkeypatch.setattr(batch, "rescore_reference", lambda config, row, result: dict(result, reference_advantage=0.3))
    config = OmegaConf.create(
        dict(
            batch=dict(
                output_dir=str(tmp_path / "dest"), concurrency=1, shard_size=2, reference_only_from=str(source_dir)
            )
        )
    )
    batch.main.__wrapped__(config)
    infer.assert_not_called()
    manifest = json.loads((tmp_path / "dest" / "manifest.json").read_text())
    assert manifest["reference_source"]["commit"] == "old"
    assert (source_dir / "generations" / "part-000000.jsonl").exists()
    config.batch.output_dir = str(tmp_path / "other")
    config.batch.shard_size = 1
    with pytest.raises(ValueError, match="original configuration"):
        batch.main.__wrapped__(config)
    config.batch.shard_size = 2
    dataset[0]["audio_path"] = "different.wav"
    with pytest.raises(ValueError, match="source data mismatch"):
        batch.main.__wrapped__(config)


@pytest.mark.parametrize(
    "header,issues",
    [
        (
            "<src=English><tgt=English>\n<src=English><tgt=\n<VERBATIM>\n",
            ["malformed_language_header", "nonstandard_verbatim_header"],
        ),
        ("<src=English><tgt=English>\n<VERBAT>>", ["nonstandard_verbatim_header"]),
        ("<src=English><tgt=English>\n<VERBATIM>", ["nonstandard_verbatim_header"]),
    ],
)
def test_reference_keeps_malformed_and_inline_headers(header, issues):
    assert batch.reference_response(header + "old body", "original ref", "English") == (
        header + "original ref",
        header,
        issues,
    )


@pytest.mark.parametrize("suffix", ["", "English\n"])
def test_unterminated_language_tag_does_not_consume_greedy_body(suffix):
    header = "<src=English><tgt=English>\n<src=English><tgt=" + suffix
    response, actual, issues = batch.reference_response(
        header + "Ladies and gentlemen, old body.", "new ref", "English"
    )
    assert actual == header
    assert response == header + "new ref"
    assert "old body" not in response
    assert "malformed_language_header" in issues
