"""预算达到实际上限才停，且不打断已经开始的 checkpoint 发布。"""

import json

import d2_run_train as runner


def test_waits_for_checkpoint_and_does_not_stop_before_actual_limit(tmp_path, monkeypatch):
    class Process:
        returncode = None

        def poll(self):
            return self.returncode

    process = Process()
    writing = tmp_path / "checkpoint-writing.json"
    request = tmp_path / "budget-stop-request.json"
    marker = tmp_path / "stop.json"
    values = iter([59.9, 60.0, 60.01, 60.02, 60.02])
    monkeypatch.setattr(runner, "budget", lambda: next(values))
    sleeps = []

    def sleep(_):
        sleeps.append(True)
        if len(sleeps) == 1:
            assert not request.exists()
        elif len(sleeps) == 2:
            assert request.exists() and not marker.exists()
            writing.write_text('{"step":48}')
        else:
            assert writing.exists() and not marker.exists()
            writing.unlink()
            marker.write_text('{"step":48,"reason":"budget"}')
            process.returncode = 0

    monkeypatch.setattr(runner.time, "sleep", sleep)
    runner.supervise(process, tmp_path, marker)
    assert len(sleeps) == 3
    assert json.loads(marker.read_text())["step"] == 48
    assert process.returncode == 0


def test_failed_child_is_not_recorded_as_successful_budget_stop(tmp_path, monkeypatch):
    class Process:
        returncode = 9

        def poll(self):
            return self.returncode

    monkeypatch.setattr(runner, "budget", lambda: 60.1)
    marker = tmp_path / "stop.json"
    runner.supervise(Process(), tmp_path, marker)
    assert not marker.exists()
