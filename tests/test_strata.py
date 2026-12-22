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


@pytest.mark.parametrize(("settings", "remaining", "expected"), [
    (None, 32, 32),
    ({"max_tokens": -1}, 8192, 4096),
    ({"max_tokens": 512}, 8192, 512),
    (None, 0, None),
])
def test_strata_managed_chat_widget_token_budget(tmp_path, monkeypatch, settings, remaining, expected):
    from types import SimpleNamespace

    from lwb.backend import BackendError, ManagedProfileBackend
    from lwb.nodes import LlamaWorkbenchChat

    config = profile(tmp_path)
    scheduler = Scheduler(Journal(tmp_path / "requests.db"), {"strata": config})
    adapter = scheduler.engine.strata
    generate = []
    calls = []

    class Session:
        def get(self, url, **kwargs):
            if url.endswith("/v1/models"):
                result = {"data": [{"id": config.model_alias}]}
            else:
                assert url.endswith("/props")
                result = {"default_generation_settings": {"n_ctx": config.context_size}}
            return SimpleNamespace(ok=True, json=lambda: result)

        def post(self, url, json, **kwargs):
            if url.endswith("/count_tokens"):
                assert json["max_tokens"] > 0
                result = {"input_tokens": config.context_size - remaining - 8, "reserved_tokens": 8}
            else:
                assert url.endswith("/chat/completions")
                generate.append(json["max_tokens"])
                result = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            return SimpleNamespace(ok=True, json=lambda: result)

    backend = SimpleNamespace(_session=Session(), server_url="http://localhost:18201",
                              context_size=config.context_size, timeout_seconds=1)
    monkeypatch.setattr(adapter, "start", lambda *_a, **_kw: backend)
    monkeypatch.setattr(adapter, "identity", lambda: {"kind": "strata", "pid": 1})
    monkeypatch.setattr(adapter, "begin_request", lambda _: calls.append("begin"))
    monkeypatch.setattr(adapter, "end_request", lambda _: calls.append("end"))
    monkeypatch.setattr(adapter, "stop", lambda lease_owner: calls.append("stop"))
    connection = ManagedProfileBackend(scheduler, "strata")
    chat = LlamaWorkbenchChat()
    args = (connection, "hello", "[]", "{}", "request-id")

    if expected is None:
        with pytest.raises(BackendError, match="context overflow"):
            chat.chat(*args, settings=settings)
    else:
        assert chat.chat(*args, settings=settings)["result"][0] == "ok"
    assert generate == ([] if expected is None else [expected])
    assert calls == ["begin", "end", "stop"]
    assert not scheduler.blocked and scheduler.lease_owner is None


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
    assert executor.history_result == {"outputs": {}, "meta": {}}
    assert executor.success is False
    assert executor.status_messages[0][0] == "execution_interrupted"


def test_native_gpu_interrupt_leaves_worker_usable(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace, ModuleType
    from lwb.scheduler import guard_executor

    class InterruptProcessingException(BaseException):
        pass

    comfy = ModuleType("comfy")
    model_management = ModuleType("comfy.model_management")
    model_management.InterruptProcessingException = InterruptProcessingException
    cancelled = threading.Event()

    def interrupt():
        if cancelled.is_set():
            raise InterruptProcessingException()

    model_management.throw_exception_if_processing_interrupted = interrupt
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", model_management)
    p = profile(tmp_path)
    scheduler = Scheduler(Journal(tmp_path / "interrupt-db"), {"model": p})
    executor = SimpleNamespace(server=SimpleNamespace(client_id=None, last_node_id="old"))
    events = []
    executor.add_message = lambda event, data, broadcast: (
        events.append((event, data, broadcast)),
        executor.status_messages.append((event, data)),
    )
    guarded = guard_executor(scheduler, lambda *args: events.append("executed"))
    with Path(p.switch_lock).open("a") as external:
        fcntl.flock(external, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr("lwb.scheduler.gpu_occupants", lambda: [])
        worker = threading.Thread(
            target=guarded,
            args=(executor, {"1": {"class_type": "KSampler"}}, "media", {"client_id": "client"}),
        )
        worker.start()
        deadline = time.monotonic() + 3
        while scheduler.gpu_wait is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert scheduler.gpu_wait is not None
        cancelled.set()
        worker.join(3)
        assert not worker.is_alive()
    assert scheduler.gpu_wait is None and scheduler.gpu.depth == 0
    assert executor.history_result == {"outputs": {}, "meta": {}}
    assert not executor.success and events[0][0] == "execution_interrupted" and events[0][2]
    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", lambda: None)
    monkeypatch.setattr("lwb.scheduler.gpu_clear", lambda: None)
    guarded(executor, {"1": {"class_type": "KSampler"}}, "next")
    assert events[-1] == "executed"

    # A targeted interruption may arrive while the previous engine is stopping.
    cancelled.clear()
    with monkeypatch.context() as context:
        context.setattr(model_management, "throw_exception_if_processing_interrupted", interrupt)
        context.setattr(scheduler, "before_graph", lambda _: cancelled.set())
        guarded(executor, {"1": {"class_type": "KSampler"}}, "handoff")
    assert events[-1][0] == "execution_interrupted"
    assert events[-1][1]["prompt_id"] == "handoff" and scheduler.gpu.depth == 0

    def system_interrupt():
        raise KeyboardInterrupt()

    monkeypatch.setattr(
        model_management, "throw_exception_if_processing_interrupted", system_interrupt
    )
    with pytest.raises(KeyboardInterrupt):
        guarded(executor, {"1": {"class_type": "KSampler"}}, "system")
