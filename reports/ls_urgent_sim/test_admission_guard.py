"""核验截止保护不会提前暂停或误停已获资源的pool。"""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("ls_admission_guard", Path(__file__).with_name("admission_guard.py"))
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


def test_admission_deadline_and_pool_identity():
    identity = {"name": "dedicated", "namespace": "boren", "cluster": "test", "created_at": "created", "workload": "w"}
    config = {"pool_identity": identity, "deadline_pst": "2026-12-16T23:00:00-08:00"}
    deadline = GUARD.datetime.fromisoformat(config["deadline_pst"]).timestamp()
    pool = {**identity, "status": {"existing_pods": 0, "scheduled_pods": 0}, "spec": {"pause": False}}
    clock = {"allocation_start_unix": None}
    assert GUARD.decision(deadline - 1, config, clock, pool) == "before_deadline"
    assert GUARD.decision(deadline, config, clock, pool) == "stop_unallocated"
    assert GUARD.decision(deadline + 86400, config, clock, pool) == "expired_date"
    pool["status"]["scheduled_pods"] = 1
    assert GUARD.decision(deadline, config, clock, pool) == "allocated"
    pool["status"]["scheduled_pods"] = 0
    clock["allocation_start_unix"] = deadline - 5
    assert GUARD.decision(deadline, config, clock, pool) == "allocated"
    pool["name"] = "different"
    with pytest.raises(ValueError, match="身份"):
        GUARD.decision(deadline, config, clock, pool)
