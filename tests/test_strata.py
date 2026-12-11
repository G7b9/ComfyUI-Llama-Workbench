import fcntl
import json
from pathlib import Path
import threading
import time
from dataclasses import asdict

import pytest

from lwb.engines import EngineManager
from lwb.scheduler import Journal, Scheduler, load_profiles
from lwb.strata import StrataProfile, strata_dead
from lwb.structured import StructuredOutputError, prepare


def profile(tmp_path):
    return StrataProfile(
        engine="strata",
        config_path=str(tmp_path / "model.json"),
        config_sha256="1" * 64,
        server_path=str(tmp_path / "server.py"),
        server_sha256="2" * 64,
        python_path="/usr/bin/python3",
        binary_sha256="3" * 64,
        switch_lock=str(tmp_path / "gpu.lock"),
        model_alias="strata-test",
        context_size=1048576,
    )


def test_profile_dispatch(tmp_path, monkeypatch):
    p = profile(tmp_path)
    file = tmp_path / "profiles.json"
    file.write_text(json.dumps({"strata": asdict(p)}))
    monkeypatch.setenv("LWB_PROFILES_FILE", str(file))
    manager = EngineManager(object())
    loaded = load_profiles()["strata"]
    assert manager.prepare(loaded) == p
    assert manager.adapter(loaded) is manager.strata


def test_strata_constrained_decoding_requires_explicit_post_validate():
    schema = {"type": "object", "properties": {"text": {"type": "string", "minLength": 2}}}
    data = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": schema},
        }
    }
    with pytest.raises(StructuredOutputError, match="constrained decoding"):
        prepare(data, backend="strata")
    body, info = prepare({**data, "structured_output_mode": "post_validate"}, backend="strata")
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert info["strategy"] == "post_validate"


def test_strata_reconcile_uses_exact_unit_generation(monkeypatch):
    identity = {"unit": "lwb-strata-" + "0" * 32 + ".service", "invocation_id": "original"}
    monkeypatch.setattr(
        "lwb.strata.unit_state",
        lambda _: {"InvocationID": "other", "ActiveState": "inactive", "MainPID": "0"},
    )
    assert not strata_dead(identity)
    monkeypatch.setattr("lwb.strata.unit_state", lambda _: None)
    assert strata_dead(identity)
    assert not strata_dead({**identity, "startup_pending": True})


def test_scheduler_starts_and_waits_with_external_lock(tmp_path, monkeypatch):
    p = profile(tmp_path)
    lock = Path(p.switch_lock).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr("lwb.scheduler.gpu_clear", lambda: None)
    monkeypatch.setattr("lwb.scheduler.gpu_occupants", lambda: [{"pid": 42}])
    scheduler = Scheduler(Journal(tmp_path / "db"), {"model": p})
    scheduler.journal.create("id", "owner", "digest")
    scheduler.journal.update("id", state="queued")
    outcomes = []

    def wait():
        acquired = scheduler.wait_for_gpu("id")
        outcomes.append(acquired)
        if acquired:
            scheduler.gpu.release()

    worker = threading.Thread(target=wait)
    worker.start()
    deadline = time.monotonic() + 3
    while scheduler.journal.get("id")["state"] != "waiting_for_gpu" and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        record = scheduler.journal.get("id")
        assert record["state"] == "waiting_for_gpu"
        assert record["gpu_wait"]["occupants"] == [{"pid": 42}]
    finally:
        lock.close()
        worker.join(3)
    assert outcomes == [True]
    assert scheduler.journal.get("id")["state"] == "queued"


def test_cancelled_wait_initializes_native_executor_history():
    from types import SimpleNamespace
    from lwb.scheduler import guard_executor

    scheduler = SimpleNamespace(wait_for_gpu=lambda *_: False)
    executor = SimpleNamespace()
    run = guard_executor(scheduler, lambda *_: pytest.fail("cancelled graph executed"))
    run(executor, {"1": {"class_type": "KSampler"}}, "prompt-id")
    assert executor.history_result == {"outputs": {}}
    assert executor.success is False
    assert executor.status_messages[0][0] == "execution_interrupted"
