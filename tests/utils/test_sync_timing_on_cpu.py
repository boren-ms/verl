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
import json

from verl.utils import sync_timing


def test_phases_and_timed_iter_accumulate(monkeypatch, capsys):
    monkeypatch.setattr(sync_timing, "ENABLED", True)
    clock = iter([0.0, 1.0, 3.0, 10.0, 10.5, 20.0, 20.25, 30.0, 30.0, 40.0])
    monkeypatch.setattr(sync_timing.time, "perf_counter", lambda: next(clock))

    timer = sync_timing.SyncTimer("trainer")  # start = 0
    with timer.phase("a"):  # 1 -> 3
        pass
    items = list(timer.timed_iter(iter([7]), "produce"))  # 10 -> 10.5, then 20 -> 20.25 (StopIteration)
    timer.add("a", 1.0)
    assert items == [7]
    assert timer.phases == {"a": 3.0, "produce": 0.75}

    timer.emit(note="x")  # total = 30 - 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("[weight_sync_timing] trainer ")
    record = json.loads(line.split(" ", 2)[2])
    assert record == {"a": 3.0, "produce": 0.75, "total": 30.0, "note": "x"}


def test_emit_is_silent_when_disabled(monkeypatch, capsys):
    monkeypatch.setattr(sync_timing, "ENABLED", False)
    timer = sync_timing.SyncTimer("x")
    timer.add("a", 1.0)
    timer.emit()
    assert capsys.readouterr().out == ""
