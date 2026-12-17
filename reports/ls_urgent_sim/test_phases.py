"""回归不完整组和重复结果不得发布，完整预检结果必须覆盖六组。"""

import json

import pytest

from reports.ls_urgent_sim.phases import verify_results


def test_publish_requires_exact_unique_paired_ids(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {
        "asr_data_source": "group",
        "asr_detail": {"extra_info": {"id": "a"}},
        "gts": "HELLO",
        "n_ref": 1,
        "n_err": 0,
    }
    path.write_text(json.dumps(row) + "\n")
    assert len(verify_results(path, {"group": {"a"}})) == 1
    with pytest.raises(ValueError, match="不完整"):
        verify_results(path, {"group": {"a", "b"}})
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="重复"):
        verify_results(path, {"group": {"a"}})
