"""预算达到实际上限才停，且不打断已经开始的 checkpoint 发布。"""

import json
import signal
import subprocess
import sys

import d2_run_train as runner


def test_actual_process_group_stops_at_budget(tmp_path, monkeypatch):
    process = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"], start_new_session=True)
    monkeypatch.setattr(runner, "budget", lambda: 60.0)
    marker = tmp_path / "stop.json"
    try:
        assert runner.supervise(process, tmp_path, marker)
        assert process.returncode == -signal.SIGTERM
        assert json.loads(marker.read_text())["reason"] == "budget"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_waits_for_checkpoint_and_does_not_stop_before_actual_limit(tmp_path, monkeypatch):
    class Process:
        pid = 123456
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = -signal.SIGTERM

    writing = tmp_path / "checkpoint-writing.json"
    writing.write_text('{"step":25}')
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("25")
    values = iter([59.9, 60.0, 60.01, 60.01])
    monkeypatch.setattr(runner, "budget", lambda: next(values))
    sleeps, kills = [], []

    def sleep(_):
        sleeps.append(True)
        if len(sleeps) == 2:
            writing.unlink()

    def kill(pid, sig):
        assert len(sleeps) == 2 and not writing.exists()
        kills.append((pid, sig))

    monkeypatch.setattr(runner.time, "sleep", sleep)
    monkeypatch.setattr(runner.os, "killpg", kill)
    marker = tmp_path / "stop.json"
    assert runner.supervise(Process(), tmp_path, marker)
    assert kills == [(123456, signal.SIGTERM)]
    assert json.loads(marker.read_text())["step"] == 25
