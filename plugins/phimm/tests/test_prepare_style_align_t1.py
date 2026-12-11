"""Check T1 spelling boundaries and fixed Fisher sampling without audio changes."""

import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).parents[1] / "src/recipe/phimm/tools/prepare_style_align_t1.py"
spec = importlib.util.spec_from_file_location("style_align_t1", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_spelling_and_noun_boundaries():
    text = "Press *9 or * then 1; **bold**. Wait till or 'til. OK okay them 'em."
    after, counts = module.rewrite(text)
    assert after == "Press  star 9 or  star  then 1; **bold**. Wait til or til. OK okay them 'em."
    assert counts == {"R2": 2, "R3": 2}
    text = "hand in the till; stealing from the till; paid at the till. the till the other people"
    after, counts = module.rewrite(text)
    assert after.endswith("the til the other people")
    assert counts["noun_excluded"] == 3


def test_fixed_quota_is_deterministic_and_preserves_metadata(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    for name in module.SOURCES:
        rows = [
            {"id": str(i), "text": "tell 'em till *9" if i < 2001 else "them", "audio_path": [f"a{i}"]}
            for i in range(26000 if name in module.QUOTAS else 1)
        ]
        (source / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    first = module.prepare(source, tmp_path / "first")
    second = module.prepare(source, tmp_path / "second")
    assert first == second
    for name, quota in module.QUOTAS.items():
        rows = [json.loads(line) for line in (tmp_path / f"first/{name}.jsonl").read_text().splitlines()]
        assert len(rows) == quota
        assert sum(bool(module.EM.search(row["text"])) for row in rows) == 2000
        assert len({row["id"] for row in rows}) == quota
        assert all(row["audio_path"] == [f"a{row['id']}"] for row in rows)
    with pytest.raises(FileExistsError):
        module.prepare(source, tmp_path / "first")
