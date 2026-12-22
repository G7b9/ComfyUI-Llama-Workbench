import json
import os
from pathlib import Path
import sys

import pytest
import requests

from lwb.process import ServerLaunchError
from scripts import check_profiles


@pytest.fixture(autouse=True)
def restore_profiles_env(monkeypatch):
    monkeypatch.delenv("LWB_PROFILES_FILE", raising=False)


def test_example_validates_offline(monkeypatch, capsys):
    monkeypatch.setattr(requests.Session, "request", lambda *a, **kw: pytest.fail("unexpected HTTP call"))
    example = Path(__file__).resolve().parents[1] / "examples/api/service-profiles.json"
    check_profiles.main([str(example)])
    output = json.loads(capsys.readouterr().out)
    assert output["valid"] and not output["build_checked"] and output["service_probes"] == {}
    assert output["profiles"]["local-model"]["capabilities"]["lifecycle"]["load"] is True
    assert output["profiles"]["remote-model"]["capabilities"]["lifecycle"]["load"] is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable path fixture")
def test_check_script_artifacts_and_bind_without_executing(tmp_path, monkeypatch, capsys):
    start = tmp_path / "launcher.sh"
    start.write_text("#!/bin/sh\nexit 37\n")
    start.chmod(0o700)
    config = tmp_path / "profiles.json"
    config.write_text(json.dumps({"services": {
        "shell": {"runtime": "script", "base_url": "http://127.0.0.1:31001/v1", "bind_host": "0.0.0.0",
                  "working_directory": str(tmp_path), "start_script": str(start)},
    }, "profiles": {"local": {"service": "shell", "model_alias": "test-model", "context_size": 1024}}}))
    monkeypatch.setattr(check_profiles, "_pidfd_api", lambda: (lambda _: os.open(os.devnull, os.O_RDONLY), None))
    attempted = []
    monkeypatch.setattr(check_profiles, "check_listen_address", lambda host, port: attempted.append((host, port)))
    check_profiles.main([str(config), "--check-build", "--check-bind"])
    assert attempted == [("0.0.0.0", 31001), ("127.0.0.1", 31001)]
    assert json.loads(capsys.readouterr().out)["script_bind_checked"]

    def occupied(*_):
        raise ServerLaunchError(str(tmp_path))

    monkeypatch.setattr(check_profiles, "check_listen_address", occupied)
    with pytest.raises(SystemExit, match="1"):
        check_profiles.main([str(config), "--check-bind"])
    err = capsys.readouterr().err
    assert "bind address or port is unavailable" in err and str(tmp_path) not in err
    start.chmod(0o600)
    with pytest.raises(SystemExit, match="1"):
        check_profiles.main([str(config), "--check-build"])
    err = capsys.readouterr().err
    assert "start_script is not an executable file" in err and str(start) not in err


def test_probe_reports_live_alias_and_exact_count_without_chat(tmp_path, monkeypatch, capsys):
    file = tmp_path / "services.json"
    file.write_text(json.dumps({"services": {"remote": {
        "runtime": "external", "base_url": "https://example.invalid/v1",
        "api_key_env": "TEST_SERVICE_KEY", "resource_group": "remote",
    }}, "profiles": {"probe": {
        "service": "remote", "model_alias": "test-model", "context_size": 2048,
        "token_count_method": "apply_template",
    }}}))
    monkeypatch.setenv("TEST_SERVICE_KEY", "synthetic-credential-value")
    responses = {
        "/v1/models": {"data": [{"id": "test-model"}]},
        "/props": {"default_generation_settings": {"n_ctx": 2048}},
        "/apply-template": {"prompt": "Token count check"},
        "/tokenize": {"tokens": [123, 456]},
    }
    called = []

    def request(session, method, url, **kwargs):
        assert kwargs["allow_redirects"] is False and session.trust_env is False
        assert session.headers["Authorization"] == "Bearer synthetic-credential-value"
        path = url.removeprefix("https://example.invalid")
        called.append((method, path))
        response = requests.Response()
        response.status_code = 200 if path in responses else 404
        response._content = json.dumps(responses[path]).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    check_profiles.main([str(file), "--probe-service", "probe"])
    output = capsys.readouterr().out
    assert "synthetic-credential-value" not in output and "https://" not in output
    assert json.loads(output)["service_probes"] == {"probe": {
        "alias_verified": True, "observed_context": 2048, "exact_text_count_verified": True,
    }}
    assert called == [("GET", "/v1/models"), ("GET", "/props"),
                      ("POST", "/apply-template"), ("POST", "/tokenize")]

    responses["/v1/models"] = {"data": [{"id": "undisclosed-alias"}]}
    with pytest.raises(SystemExit, match="1"):
        check_profiles.main([str(file), "--probe-service", "probe"])
    err = capsys.readouterr().err
    assert "check endpoint access, alias and context" in err and "undisclosed-alias" not in err
