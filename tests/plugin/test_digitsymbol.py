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
"""验证 DigitSymbol 正式入口、lexical DWER 和离线覆盖审计。"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from plugins.phimm.scripts.digitsymbol import score
from plugins.phimm.scripts.digitsymbol.prepare import immutable_write


def test_official_config():
    root = Path(__file__).resolve().parents[2]
    directory = root / "plugins/phimm/src/recipe/phimm/config"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    search_path = f"hydra.searchpath=[file://{directory},file://{root / 'verl/trainer/config'}]"
    with initialize_config_dir(config_dir=str(directory / "v2611_dev/eval"), version_base=None):
        config = compose(config_name="eval_digitsymbol_hint", overrides=[search_path])
    assert config.data.max_audio_dur is None
    assert config.data.max_prompt_length == 2048
    assert config.trainer.val_only and not config.asr.context_aware.enable
    assert config.trainer.nnodes == 1 and config.trainer.n_gpus_per_node == 8
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert not config.actor_rollout_ref.rollout.val_kwargs.do_sample
    for dataset, (source, domain) in zip(config.data.val_data[0], score.DATASETS.items(), strict=True):
        assert dataset.jsonl_paths == f"{score.OUTPUT_ROOT}/en-US/{domain}.jsonl"
        assert dataset.add_task_info == {
            "style": "display",
            "language": "English",
            "lang_hint": True,
            "locale": "en-US",
        }
        assert dataset.post_process.add_field.fields.data_source == source
        assert "entity_transcription" in dataset.post_process.verl_format.extra_keys
        reward = config.rewards[config.reward_map[source]]
        assert reward.name == "eval_score"
        assert reward.reward_kwargs == {"locale": "en-us", "compute_eer": False}
    assert "alnum_baseline_eval" not in OmegaConf.to_yaml(config)


@pytest.fixture
def audit_input():
    manifest = [{"id": "uuid-1", "text": "Pay $20.", "entity_transcription": "pay twenty dollars"}]
    row = {
        "asr_detail": {"extra_info": {"id": "uuid-1"}, "segment_outputs": ["<ASR><TXT>Pay $20.</TXT></ASR>"]},
        "gts": "Pay $20.",
        "output": "Pay $20.",
        "input": "Transcribe the audio clip into text.\nThe language is English.",
        "dter_n_err": 0,
        "dter_n_ref": 2,
    }
    return row, manifest


def test_audit_and_cleanup(audit_input):
    row, manifest = audit_input
    audit, pairs = score.audit_dataset([row], manifest)
    assert audit["rows"] == 1
    assert audit["native_dtter_percent"] == 0
    assert pairs == [("uuid-1", "Pay $20.")]


@pytest.mark.parametrize(
    "problem", ["duplicate", "missing", "extra", "reference", "segments", "prompt", "lexical", "manifest"]
)
def test_audit_rejects_invalid_results(audit_input, problem):
    row, manifest = copy.deepcopy(audit_input)
    rows = [row]
    if problem == "duplicate":
        rows.append(row)
    elif problem == "missing":
        rows = []
    elif problem == "extra":
        row["asr_detail"]["extra_info"]["id"] = "unexpected"
    elif problem == "reference":
        row["gts"] = "pay twenty dollars"
    elif problem == "segments":
        row["asr_detail"]["segment_outputs"].append("extra")
    elif problem == "prompt":
        row["input"] = "verbatim"
    elif problem == "lexical":
        del manifest[0]["entity_transcription"]
    else:
        manifest.append(manifest[0])
    with pytest.raises(ValueError):
        score.audit_dataset(rows, manifest)


def test_official_count_parsing():
    assert score.parse_cli_counts(
        "TER is 1.25. Number of edits is 2, number of tokens is 160. There are 9 data points", "dtter"
    ) == {"n_err": 2, "n_ref": 160, "n_utterances": 9}
    assert score.parse_cli_counts("#edits\t2\t#TxWords\t20", "dwer") == {"n_err": 2, "n_ref": 20}
    with pytest.raises(ValueError):
        score.parse_cli_counts("partial result", "dtter")


@pytest.mark.parametrize("metric", ["dtter", "dwer"])
def test_cli_protocol(tmp_path, monkeypatch, metric):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        output = (
            "TER is 10.00. Number of edits is 2, number of tokens is 20. There are 1 data points"
            if metric == "dtter"
            else "wer\t10.00%\t#edits\t2\t#TxWords\t20"
        )
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(score.subprocess, "run", run)
    result = score.run_cli(
        {
            "pack": tmp_path,
            "dataset": "test",
            "metric": metric,
            "tsv": tmp_path / "input.tsv",
            "out": tmp_path,
            "reference": "Transcription",
        }
    )
    command, kwargs = calls[0]
    assert result["counts"]["n_err"] == 2
    assert result["percent"] == 10
    if metric == "dwer":
        assert "-d" in command
        assert command[command.index("--transcol") + 1] == "2"
        assert command[command.index("-l") + 1] == "en-us"
    else:
        assert command[command.index("--ter_type") + 1] == "disfluencytolerant"
    assert kwargs["env"]["DOTNET_ROOT"] == str(tmp_path / "dotnet")


def test_dwer_only_reuses_generations_with_lexical_reference(tmp_path, monkeypatch, audit_input):
    row, manifest = audit_input
    run_dir, out = tmp_path / "run", tmp_path / "audit"
    config = {
        "trainer": {"val_only": True},
        "asr": {"context_aware": {"enable": False}},
        "actor_rollout_ref": {
            "model": {"lora_rank": 0, "path": "test-checkpoint"},
            "rollout": {"val_kwargs": {"do_sample": False}},
        },
    }
    run_dir.mkdir()
    OmegaConf.save(OmegaConf.create(config), run_dir / "effective_config.yaml")
    for source, domain in score.DATASETS.items():
        directory = run_dir / "val_data_gen" / source
        directory.mkdir(parents=True)
        (directory / "0.jsonl").write_text(json.dumps(row) + "\n")
        (tmp_path / "en-US").mkdir(exist_ok=True)
        (tmp_path / "en-US" / f"{domain}.jsonl").write_text(json.dumps(manifest[0]) + "\n")

    def run_cli(job):
        assert job["metric"] == "dwer"
        assert job["reference"] == "Transcription"
        assert job["tsv"].read_text() == "uuid-1\tPay $20.\tpay twenty dollars\n"
        return {"dataset": job["dataset"], "metric": "dwer", "percent": 10.0099}

    monkeypatch.setattr(score, "run_cli", run_cli)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(out),
            "--manifest-root",
            str(tmp_path),
            "--pack-dir",
            str(tmp_path),
            "--metrics",
            "dwer",
        ],
    )
    score.main()
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["records"]) == 2
    assert summary["records"][0]["within_0_10pp"] is True


def test_publish_is_immutable_and_read_back(tmp_path):
    target = str(tmp_path / "manifest.jsonl")
    immutable_write(target, b"original")
    immutable_write(target, b"original")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        immutable_write(target, b"changed")
