"""研究线：沿用ASRTrainerSync，只在seed验证返回时增加评测对齐门禁。"""

import json
import os
from pathlib import Path

from recipe.phimm.agentic.trainer import ASRTrainerSync
from reports.ls_urgent_rl100.prepare import now
from reports.ls_urgent_rl100.seed_gate import verify_seed


class LSUrgentTrainer(ASRTrainerSync):
    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        metrics = super()._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)
        if self.global_steps == 0:
            approval = json.loads(Path(os.environ["LSURGENT_APPROVAL_FILE"]).read_text())
            if approval.get("experiment_checks_approved") is not True:
                raise ValueError("实验五项检查未获批准，禁止训练")
            tolerance = approval["seed_alignment_relative_tolerance"]
            observations = verify_seed(metrics, tolerance)
            destination = Path(self.config.trainer.validation_data_dir) / "seed_gate.json"
            destination.write_text(json.dumps({"observed_pst": now(), "clean": observations}, indent=2))
        return metrics
