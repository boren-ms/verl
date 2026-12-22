"""Researcher 批准的 s5 恢复必须保留八卡模型、优化器和 DataLoader 游标。"""

import pytest
import torch
from d2_run_train import validate_s5_resume


@pytest.mark.parametrize("fault", [None, "missing_optimizer", "wrong_cursor"])
def test_s5_resume_requires_complete_eight_rank_state(tmp_path, fault):
    checkpoint = tmp_path / "global_step_5"
    checkpoint.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("5\n")
    for rank in range(8):
        for prefix in ("model", "optim", "extra_state"):
            (checkpoint / f"{prefix}_world_size_8_rank_{rank}.pt").write_bytes(b"nonempty")
        torch.save({"_num_yielded": 6 if rank == 7 and fault == "wrong_cursor" else 5}, checkpoint / f"data_{rank}.pt")
    if fault == "missing_optimizer":
        (checkpoint / "optim_world_size_8_rank_7.pt").unlink()
    if fault:
        with pytest.raises(ValueError):
            validate_s5_resume(tmp_path)
    else:
        validate_s5_resume(tmp_path)
