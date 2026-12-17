"""同一模型先120条端到端预检，再逐组调用原ASR验证并提交完整组。"""

import hashlib
import json
import time
from collections import defaultdict

import blobfile as bf
from torch.utils.data import Subset
from torchdata.stateful_dataloader import StatefulDataLoader

from recipe.phimm.agentic.trainer import ASRTrainerSync
from reports.ls_urgent_sim.phases import PREFIX, ROOT, SOURCES, verify_results
from verl.utils.dataset.rl_dataset import collate_fn


class LSPhasedEvalTrainer(ASRTrainerSync):
    def _validate(self):
        if not self.config.trainer.val_only:
            raise ValueError("本入口仅允许验证，不执行训练")
        dataset = self.val_dataset
        indices, expected = defaultdict(list), defaultdict(set)
        groups = dataset.groups if dataset.groups is not None else ([i] for i in range(len(dataset)))
        for index, group in enumerate(groups):
            if len(group) != 1:
                raise ValueError("LS应当每句独立，不允许上下文分组")
            row = dataset.ds[group[0]]
            source, identifier = row["data_source"], str(row["extra_info"]["id"])
            if identifier in expected[source]:
                raise ValueError("重复LS id")
            indices[source].append(index)
            expected[source].add(identifier)
        if {key: len(value) for key, value in indices.items()} != SOURCES:
            raise ValueError("六组数据覆盖发生变化")
        first = [i for key in SOURCES for i in indices[key][:20]]
        probe_expected = {
            key: {
                str(dataset.ds[(dataset.groups[i][0] if dataset.groups is not None else i)]["extra_info"]["id"])
                for i in indices[key][:20]
            }
            for key in SOURCES
        }
        phases = [("preflight", first, probe_expected)]
        phases += [("groups/" + key, indices[key], {key: expected[key]}) for key in SOURCES]
        metrics = {}
        for phase, selection, coverage in phases:
            destination = ROOT / phase
            self.config.trainer.validation_data_dir = str(destination)
            self.config.asr.validation_remote_dir = PREFIX + "/" + phase
            self.val_dataloader = StatefulDataLoader(
                Subset(dataset, selection),
                batch_size=self.config.data.val_batch_size,
                num_workers=self.config.data.dataloader_num_workers,
                shuffle=False,
                drop_last=False,
                collate_fn=collate_fn,
            )
            start = time.time()
            print("LS_PHASE_BEGIN=" + json.dumps({"phase": phase, "count": len(selection)}), flush=True)
            measured = super()._validate()
            for future in self._dump_futures:
                future.result()
            self._dump_futures.clear()
            path = destination / f"{self.global_steps}.jsonl"
            rows = verify_results(path, coverage)
            bf.copy(str(path), PREFIX + "/" + phase + "/results.jsonl", overwrite=True)
            marker = {
                "phase": phase,
                "count": len(rows),
                "counts": {key: len(ids) for key, ids in coverage.items()},
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "seconds": time.time() - start,
                "preflight_passed": True,
            }
            (destination / "complete.json").write_text(json.dumps(marker, indent=2))
            bf.copy(str(destination / "complete.json"), PREFIX + "/" + phase + "/complete.json", overwrite=True)
            print("LS_PHASE_COMPLETE=" + json.dumps(marker), flush=True)
            if phase != "preflight":
                metrics.update(measured)
        return metrics
