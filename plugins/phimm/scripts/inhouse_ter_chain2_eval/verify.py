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
"""Read-only audits of reused/new TER results, including generated history2 chains."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "plugins/phimm/src"), str(REPO)]

import blobfile as bf  # noqa: E402 - import after runtime setup/checks
from omegaconf import OmegaConf  # noqa: E402 - import after runtime setup/checks

from recipe.phimm.agentic.context_prompt import ContextPrompt  # noqa: E402 - import after runtime setup/checks
from recipe.phimm.data.inhouse_dtest_enus import (  # noqa: E402 - import after runtime setup/checks
    DATA_SOURCES,
    OUTPUT_ROOTS,
)
from recipe.phimm.data.prompts import get_task_prompt  # noqa: E402 - import after runtime setup/checks
from recipe.phimm.tools.inhouse_entity_report import audit_rows  # noqa: E402 - import after runtime setup/checks

EXPECTED = dict(conversation=(32, 731), meetings=(10, 740), product=(5, 596), shiproom=(5, 734), dictation=(113, 774))


def load(uri):
    with bf.BlobFile(str(uri), "rb") as f:
        raw = f.read()
    return raw


def audit_dataset(path, manifest, *, with_context, chain_size):
    raw, reference_raw = load(path), load(manifest)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    expected = [json.loads(line) for line in reference_raw.splitlines() if line.strip()]
    checked = []
    for row in rows:
        detail = json.loads(row["asr_detail"])
        contexts = []
        for i, text in enumerate(detail["segment_outputs"]):
            if not isinstance(text, str):
                raise ValueError("Non-text saved segment output")
            if with_context:
                if i == 0 or (chain_size > 0 and i % chain_size == 0):
                    context = ContextPrompt("text", prefix=None, max_history=2)
                contexts.append(context.prompt)
                context.observe(text)
            else:
                contexts.append("")
        if contexts != detail["previous_contexts"]:
            raise ValueError(f"Context chain mismatch: {path}")
        # Only an in-memory copy is passed to the shared independent-context auditor.
        checked.append({**row, "asr_detail": json.dumps({**detail, "previous_contexts": [""] * len(contexts)})})
    counts = audit_rows(
        checked,
        expected,
        include_eer=False,
        expected_prompt=get_task_prompt(style="display", language="English", lang_hint=True),
    )
    source = expected[0]["data_source"]
    if (counts["parents"], counts["segments"]) != EXPECTED[source]:
        raise ValueError(f"Wrong coverage for {source}")
    return dict(
        dataset=source,
        **counts,
        dter=counts["dter_n_err"] / counts["dter_n_ref"],
        detail_path=str(path),
        detail_sha256=hashlib.sha256(raw).hexdigest(),
        manifest=str(manifest),
        manifest_sha256=hashlib.sha256(reference_raw).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--old-root", type=Path, required=True)
    p.add_argument("--result-root", help="New val_data_gen root; omit to audit only the three reused datasets")
    p.add_argument("--ray-evidence", type=Path, help="Native job JSON with exact submission_id and status=SUCCEEDED")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    oldcase = {"chain2": "chain2"}[plan["case"]]
    oldstate = json.loads((a.old_root / "state.json").read_text())["cases"][oldcase]
    if oldstate["native_ray_status"] != "SUCCEEDED" or oldstate["phase"] != "EVAL_SUCCEEDED_VERIFIED":
        raise ValueError("Old native Ray success/full verification missing")
    olddir = a.old_root / "artifacts" / oldcase
    oldcfg = OmegaConf.load(olddir / "effective_config.yaml")
    cfg = OmegaConf.load(a.plan.with_name("effective_chain2_local.yaml"))
    for key in ["enable", "chain_size", "max_history", "mode", "validation_source", "prefix"]:
        if OmegaConf.select(oldcfg.asr.context_aware, key) != plan["context"].get(key):
            raise ValueError(f"Cannot reuse changed context setting: {key}")
    for key in [
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.model.lora_rank",
        "actor_rollout_ref.rollout",
        "data.max_audio_dur",
        "data.max_prompt_length",
        "data.max_response_length",
        "data.max_model_length",
    ]:
        x, y = OmegaConf.select(oldcfg, key), OmegaConf.select(cfg, key)
        if key == "actor_rollout_ref.rollout":
            x, y = OmegaConf.to_container(x, resolve=True), OmegaConf.to_container(y, resolve=True)
            # Experiment labels route trace output and are not decoding controls.
            for value in (x, y):
                value.get("trace", {}).pop("experiment_name", None)
        if x != y:
            raise ValueError(f"Cannot reuse changed decoding control: {key}")
    if a.result_root:
        if a.ray_evidence is None:
            p.error("--result-root requires --ray-evidence")
        native = json.loads(a.ray_evidence.read_text())
        if native["submission_id"] != plan["submission_id"] or native["status"] != "SUCCEEDED":
            raise ValueError("Exact new native Ray SUCCEEDED required")
        newmetrics = json.loads(load(a.result_root + "/0.metrics.json"))["metrics"]
    oldmetrics = json.loads((olddir / "val_data_gen/0.metrics.json").read_text())["metrics"]
    result = []
    for name, source in DATA_SOURCES["ter"].items():
        reuse = source in plan["reuse_sources"]
        if not reuse and not a.result_root:
            continue
        path = str(olddir / "val_data_gen" / source / "0.jsonl") if reuse else a.result_root + f"/{source}/0.jsonl"
        record = audit_dataset(
            path,
            f"{OUTPUT_ROOTS['ter']}/{name}.jsonl",
            with_context=bool(oldcfg.asr.context_aware.enable) if reuse else plan["context"]["enable"],
            chain_size=oldcfg.asr.context_aware.chain_size if reuse else plan["context"]["chain_size"],
        )
        saved = (oldmetrics if reuse else newmetrics)[f"val-core/{source}/dter_p_err/mean@1"]
        if not math.isclose(record["dter"], saved, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Native metrics and raw counts disagree")
        if reuse:
            receipt = next(
                r for r in oldstate["result"]["receipts"] if r["relative"] == f"val_data_gen/{source}/0.jsonl"
            )
            if record["detail_sha256"] != receipt["sha256"]:
                raise ValueError("Reused artifact changed since durable readback")
        record.update(reused=reuse, submission_id=oldstate["submission_id"] if reuse else plan["submission_id"])
        result.append(record)
    complete = len(result) == 5
    summary = dict(
        case=plan["case"],
        complete=complete,
        datasets=result,
        primary_aggregation="equal_dataset_mean",
        reuse_note="Final2082 chain1 resets every segment; every saved previous_context is empty"
        if oldcase == "chain1"
        else None,
    )
    if complete:
        totals = {k: sum(r[k] for r in result) for k in ["parents", "segments", "dter_n_err", "dter_n_ref"]}
        if (totals["parents"], totals["segments"]) != (165, 3575):
            raise ValueError("Full five-dataset coverage not met")
        summary.update(
            total=totals,
            weighted_ter=totals["dter_n_err"] / totals["dter_n_ref"],
            macro_ter=sum(r["dter"] for r in result) / 5,
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"case": plan["case"], "complete": complete, "audited_datasets": [r["dataset"] for r in result]}))


if __name__ == "__main__":
    main()
