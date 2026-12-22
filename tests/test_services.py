import os
from pathlib import Path
import socket
import sys
from textwrap import dedent
import threading
from types import SimpleNamespace

import pytest
import requests

from lwb.engines import EngineManager
from lwb.process import OWNED_SERVER, ServerLaunchError
from lwb.services import (
    GenericScriptService,
    ServiceConfig,
    ServiceProfile,
    _pidfd_api,
    owns_listener,
    parse_service_profiles,
    probe_model,
    script_observation,
)


def test_admin_service_config_combines_named_service_and_profile():
    services = {"endpoint": {"runtime": "external", "base_url": "https://example.test/llm/v1"}}
    profiles = {
        "q4": {"service": "endpoint", "model_alias": "org/model", "context_size": 4096},
        "legacy": {"binary_path": "/bin/llama", "model_path": "/data/model.gguf"},
    }
    profile = parse_service_profiles(services, profiles)["q4"]
    assert profile.base_url == "https://example.test/llm"
    assert (profile.engine, profile.port, profile.resource_group) == ("external", 443, "local")
    assert not profile.managed and not profile.auto_start and not profile.auto_unload
    for override in ({"auto_start": True}, {"stop_script": "/bin/false"}, {"switch_lock": "/tmp/lock"}):
        with pytest.raises(ValueError):
            ServiceConfig(**services["endpoint"], **override)
    with pytest.raises(ValueError):
        parse_service_profiles(services, {"q4": {**profiles["q4"], "model_alias": "/private/model"}})
    with pytest.raises(ValueError):
        parse_service_profiles(services, {"q4": {**profiles["q4"], "start_script": "/bin/false"}})


def test_external_backend_only_connects_to_registered_endpoint(monkeypatch):
    config = ServiceProfile(
        ServiceConfig("external", "https://example.test/v1", resource_group="remote"),
        "external", "q4", "org/model", 4096,
    )
    manager = EngineManager(OWNED_SERVER)
    called = []

    def request(session, method, url, **kwargs):
        called.append((method, url, kwargs["allow_redirects"]))
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"data": [{"id": "other"}, {"id": "org/model", "context_length": 4096}]}'
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    assert manager.adapter(config) is manager.external
    with pytest.raises(ServerLaunchError, match="no managed lifecycle"):
        manager.start(config, lease_owner="test")
    backend = manager.external.backend(config)
    assert not called and not backend.owned_by_workbench
    assert probe_model(config, backend) == ("org/model", 4096)
    assert called == [("GET", "https://example.test/v1/models", False)]
    assert manager.current is OWNED_SERVER
    backend._session.close()


def test_remote_job_runs_while_local_gpu_is_quarantined(tmp_path, monkeypatch):
    import json
    from lwb.scheduler import Journal, LifecycleConflict, Scheduler

    name = "remote-q4"
    config = ServiceProfile(
        ServiceConfig("external", "https://example.test/v1", resource_group="remote"),
        "remote", name, "qw", 4096,
    )
    scheduler = Scheduler(Journal(tmp_path / "requests.db"), {name: config})
    queue = []
    scheduler.queue = SimpleNamespace(mutex=threading.RLock(), queue=queue, put=queue.append)
    scheduler.blocked = True
    monkeypatch.setattr(scheduler.gpu, "acquire", lambda **_: pytest.fail("external took local GPU gate"))
    requests_seen = []

    def request(session, method, url, **kwargs):
        requests_seen.append((method, url))
        response = requests.Response()
        response.status_code = 200
        payload = ({"data": [{"id": "qw"}]} if method == "GET" else
                   {"model": "qw", "choices": [{"message": {"content": "pong"}}]})
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    payload = {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}
    job = scheduler.submit("client", name, payload)
    assert scheduler.run(job["request_id"])["state"] == "completed"
    assert requests_seen == [("GET", "https://example.test/v1/models"),
                             ("POST", "https://example.test/v1/chat/completions")]
    assert scheduler.blocked and scheduler.runtime_snapshot()["resident_profile"] is None
    with pytest.raises(LifecycleConflict):
        scheduler.submit_operation("admin", name, "unload", mode="when_idle")


def _write_executable(path, script):
    path.write_text(f"#!{sys.executable}\n" + dedent(script))
    path.chmod(0o700)
    return str(path)


def _script_profile(tmp_path, start, stop="", port=34599):
    return ServiceProfile(
        ServiceConfig("script", f"http://127.0.0.1:{port}/v1",
                      start_script=start, stop_script=stop, working_directory=str(tmp_path),
                      startup_timeout=1, shutdown_timeout=1),
        "service", "q4", "qw", 4096,
    )


def _require_pidfd():
    try:
        open_handle, _ = _pidfd_api()
        os.close(open_handle(os.getpid()))
    except (OSError, ServerLaunchError) as exc:
        pytest.skip(f"process handles unavailable: {exc}")


@pytest.fixture
def process_handles(monkeypatch):
    """Test adapter control flow on Python builds with no pidfd wrapper."""
    opened = {}

    def open_handle(pid):
        fd = os.open(os.devnull, os.O_RDONLY)
        opened[fd] = pid
        return fd

    def send(fd, sig):
        os.kill(opened[fd], sig)

    monkeypatch.setattr("lwb.services._pidfd_api", lambda: (open_handle, send))
    return opened, send


def test_script_reuse_busy_protection_and_exact_stop(tmp_path, monkeypatch, process_handles):
    start = _write_executable(tmp_path / "start", """
        import os
        import time
        assert os.environ["LWB_PROFILE_ID"] == "q4"
        assert os.environ["LWB_CONTEXT_SIZE"] == "4096"
        while True:
            time.sleep(1)
    """)
    stop = str(tmp_path / "stop")
    config = _script_profile(tmp_path, start, stop)
    monkeypatch.setattr("lwb.process.check_listen_address", lambda *_: None)
    monkeypatch.setattr("lwb.services.owns_listener", lambda *_: True)
    monkeypatch.setattr("lwb.services.probe_model", lambda *_args, **_kw: ("qw", 4096))
    service = GenericScriptService()
    identities = []

    def stop_hook(command, *, env, pass_fds, **_):
        pidfd = int(env["LWB_PIDFD"])
        assert command == [stop] and pass_fds == (pidfd,)
        assert process_handles[0][pidfd] == identities[0]["pid"]
        process_handles[1](pidfd, 15)
        Path(tmp_path, "stopped").write_text(env["LWB_INSTANCE_ID"])

    monkeypatch.setattr("lwb.services.subprocess.run", stop_hook)
    backend = service.start(config, "test", on_identity=identities.append)
    again = None
    try:
        instance, = identities
        assert script_observation(instance) == "running"
        again = service.start(config, "test")
        assert service.identity() == instance
        service.begin_request("test")
        with pytest.raises(ServerLaunchError, match="active"):
            service.stop("test")
        service.end_request("test")
    finally:
        service.stop("test")
        backend._session.close()
        if again is not None:
            again._session.close()
    assert script_observation(instance) == "stopped"
    assert (tmp_path / "stopped").read_text() == instance["instance_id"]


@pytest.mark.parametrize("fail", ["mismatch", "timeout"])
def test_bad_model_and_start_timeout_reap_process(tmp_path, monkeypatch, fail, process_handles):
    start = _write_executable(tmp_path / "start", """
        import time
        time.sleep(30)
    """)
    config = _script_profile(tmp_path, start)
    service = GenericScriptService()
    identity = []
    monkeypatch.setattr("lwb.process.check_listen_address", lambda *_: None)
    monkeypatch.setattr("lwb.services.owns_listener", lambda *_: fail == "mismatch")
    response = requests.Response()
    response.status_code = 200
    response._content = b'{"data": [{"id": "another-model"}]}'
    monkeypatch.setattr("lwb.services._DirectSession.get", lambda *_a, **_kw: response)
    with pytest.raises(ServerLaunchError, match="model alias" if fail == "mismatch" else "timed out"):
        service.start(config, "test", on_identity=identity.append, wait_seconds=0.15)
    assert script_observation(identity[0]) == "stopped"
    assert service.process is None


def test_real_foreground_openai_and_binding_ownership(tmp_path):
    from lwb.scheduler import Journal, Scheduler

    _require_pidfd()
    try:
        external = socket.socket(socket.AF_INET)
    except PermissionError:
        pytest.skip("TCP sockets unavailable in sandbox")
    with external:
        external.bind(("127.0.0.2", 0))
        external.listen()
        port = external.getsockname()[1]
        start = _write_executable(tmp_path / "start", """
            from http.server import BaseHTTPRequestHandler, HTTPServer
            import os

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    assert self.path == "/v1/models"
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"data": [{"id": "qw", "max_model_len": 4096}]}')

                def do_POST(self):
                    import json
                    assert self.path == "/v1/chat/completions"
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    assert body["model"] == "qw" and body["stream"] is False
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"choices": [{"message": {"content": "pong"}}]}')

            HTTPServer((os.environ["LWB_BIND_HOST"], int(os.environ["LWB_PORT"])), Handler).serve_forever()
        """)
        config = ServiceProfile(
            ServiceConfig("script", f"http://127.0.0.1:{port}/v1", start_script=start,
                          working_directory=str(tmp_path), startup_timeout=5, shutdown_timeout=1,
                          auto_start=False),
            "service", "q4", "qw", 4096,
        )
        scheduler = Scheduler(Journal(tmp_path / "jobs.sqlite3"), {"q4": config})
        queue = []
        scheduler.queue = SimpleNamespace(mutex=threading.RLock(), queue=queue, put=queue.append)

        def next_job():
            prompt = queue.pop(0)[2]
            return scheduler.run(prompt["1"]["inputs"]["request_id"])

        payload = {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}
        try:
            scheduler.submit("inference", "q4", payload)
            assert "Automatic startup disabled" in next_job()["error"]["message"]
            assert not scheduler.engine.script.process
            scheduler.submit_operation("admin", "q4", "load")
            assert next_job()["state"] == "ready"
            pid = scheduler.engine.script.process.pid
            assert owns_listener(pid, "127.0.0.1", port)
            assert not owns_listener(pid, "127.0.0.2", port)
            scheduler.submit("inference", "q4", payload)
            result = next_job()
            assert result["state"] == "completed"
            assert result["response"]["choices"][0]["message"]["content"] == "pong"
            assert result["model"]["token_counting"]["available"] is False
            scheduler.submit("inference", "q4", payload, count_only=True)
            assert "Exact input token counting is unavailable" in next_job()["error"]["message"]
            scheduler.submit_operation("admin", "q4", "unload", mode="when_idle")
            assert next_job()["result"] == {"released": True}
        finally:
            if scheduler.engine.script.owner:
                scheduler.engine.script.stop(scheduler.engine.script.owner)
        assert owns_listener(os.getpid(), "127.0.0.2", port)


def test_occupied_endpoint_refuses_spawn(tmp_path, monkeypatch, process_handles):
    service = GenericScriptService()
    config = _script_profile(tmp_path, str(tmp_path / "unused"))

    def occupied(*_):
        raise ServerLaunchError("occupied")

    monkeypatch.setattr("lwb.process.check_listen_address", occupied)
    with pytest.raises(ServerLaunchError, match="occupied"):
        service.start(config, "test")
    assert service.process is None
