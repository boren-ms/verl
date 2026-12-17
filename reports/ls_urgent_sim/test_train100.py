"""核验按条数比例抽样、固定seed及输入重排不影响入选清单。"""

import zipfile

import pytest

from reports.ls_urgent_sim.train100 import POPULATION, quotas, select_rows, zip_offsets


def test_proportional_sample_is_order_invariant():
    allocation = quotas(12800, POPULATION)
    assert sum(allocation.values()) == 12800
    total = sum(POPULATION.values())
    assert all(abs(allocation[key] - 12800 * value / total) < 1 for key, value in POPULATION.items())
    population = {"a": 13, "b": 21, "c": 8}
    rows = [{"id": f"{key}-{i}", "ls_split": key} for key, n in population.items() for i in range(n)]
    first = select_rows(rows, 16, 20261217, population)
    assert first == select_rows(list(reversed(rows)), 16, 20261217, population)
    assert len({row["id"] for row in first}) == 16
    assert first != select_rows(rows, 16, 42, population)
    with pytest.raises(ValueError, match="母体"):
        select_rows(rows[:-1], 16, 20261217, population)


@pytest.mark.parametrize("prefix", [0, 2**32 + 64])
def test_audio_range_points_to_payload_across_zip64_boundary(tmp_path, prefix):
    path = tmp_path / "audio.zip"
    payload = b"RIFFactual audio payload"
    # seek产生稀疏前缀，不写入4GiB数据；真实覆盖Zip64中央目录offset extra。
    with path.open("wb") as stream:
        stream.seek(prefix)
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("noisy/a.wav", payload)
    offset, length = zip_offsets(path)["noisy/a.wav"]
    with path.open("rb") as stream:
        stream.seek(offset)
        assert stream.read(length) == payload
