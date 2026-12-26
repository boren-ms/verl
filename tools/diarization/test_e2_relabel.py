"""验证文本原样保留、独占最大重叠与平局保留全局映射。"""

import json
import os
from argparse import Namespace

import pytest
from e2_fuse import main, merged, read_turns, relabel


def test_text_and_times_unchanged_with_local_changes_and_ties():
    segments = [
        {"Start": a, "End": b, "Speaker": s, "Content": text}
        for a, b, s, text in [
            (0, 10, "A", "Hello world!"),
            (10, 20, "B", "中文&原样"),
            (20, 22, "A", "Keep this whole sentence."),
            (30, 31, "A", "Change speaker only."),
            (40, 41, "B", "No overlap."),
        ]
    ]
    fused = {"one": {"F": [(0, 10), (20, 21)], "G": [(10, 20), (21, 22), (30, 31)]}}
    result, audit = relabel([{"id": "one", "raw_response": json.dumps(segments)}], fused)
    output = json.loads(result[0]["raw_response"])
    assert [s["Speaker"] for s in output] == ["F", "G", "F", "G", "G"]
    assert [{k: v for k, v in s.items() if k != "Speaker"} for s in output] == [
        {k: v for k, v in s.items() if k != "Speaker"} for s in segments
    ]
    assert audit["one"]["ties_or_no_overlap_kept_global_mapping"] == 2


def test_empty_fusion_keeps_source_partition():
    segments = [{"Start": 0, "End": 1, "Speaker": "A", "Content": "text"}]
    output, _ = relabel([{"id": "empty", "raw_response": json.dumps(segments)}], {})
    assert json.loads(output[0]["raw_response"])[0]["Speaker"] == "original:A"
    assert merged([(0, 2), (1, 3), (3, 4), (5, 6)]) == [(0, 4), (5, 6)]


@pytest.mark.skipif(not os.environ.get("DOVER_LAP_PYTHON"), reason="requires the official DOVER-Lap environment")
def test_official_cli_writes_fusion_rttm(tmp_path):
    segments = [{"Start": 0, "End": 2, "Speaker": "A", "Content": "Keep this text."}]
    details = tmp_path / "details.jsonl"
    details.write_text(json.dumps({"id": "one", "raw_response": json.dumps(segments)}) + "\n")
    acoustic = tmp_path / "acoustic.rttm"
    acoustic.write_text("SPEAKER one 1 0.000 2.000 <NA> <NA> B <NA> <NA>\n")
    uem = tmp_path / "reference.uem"
    uem.write_text("one 1 0 2\n")
    output = tmp_path / "fused"
    main(Namespace(inputs=[details, acoustic], uem=uem, output=output))
    assert set(read_turns(output / "fused.rttm")) == {"one"}
    result = json.loads((output / "details.jsonl").read_text())
    assert json.loads(result["raw_response"])[0]["Content"] == "Keep this text."
