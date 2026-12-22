import json
import subprocess
from types import SimpleNamespace

import pytest

from lwb.catalog import Catalog, capabilities
from lwb.engines import EngineManager, fingerprint
from lwb.nodes import LlamaWorkbenchManagedProfile
from lwb.scheduler import ManagedServerProfile
from lwb.services import ServiceConfig, ServiceProfile
from lwb.strata import StrataProfile
from lwb.version import build_version


def fake_scheduler(profiles, runtime=None, model=None, wait=None, blocked=False):
    runtime = runtime or {"state": "idle", "resident_profile": None}
    scheduler = SimpleNamespace(
        profiles=profiles,
        journal=SimpleNamespace(meta=lambda key: model),
        runtime_snapshot=lambda: runtime,
        last_used=4,
        idle_seconds=30,
        gpu_wait=wait,
        queue=object(),
        blocked=blocked,
        release_workflow=lambda: pytest.fail("Unexpected unload"),
    )
    scheduler.catalog = Catalog(scheduler)
    return scheduler


def test_catalog_uses_observations_and_filters_historical_runtime_metadata():
    config = ManagedServerProfile(
        binary_path="/private/llama-server", model_path="/private/model.gguf",
        api_key_env="SECRET_API_KEY", model_alias="model",
    )
    historical = {
        "profile": "llama", "engine": "llama.cpp", "source": "runtime_probe",
        "model_id": "/private/model.gguf", "n_ctx": config.context_size,
        "instance": {"pid": 1234, "command": ["/private/llama-server", "SECRET_API_KEY"]},
        "weight_identity": {"filename": "model.gguf", "path": "/private/model.gguf"},
    }
    runtime = {"state": "waiting", "profile_states": {"llama": "waiting"}, "resident_profile": None}
    wait = {"occupants": [{"pid": 567, "used_mib": 512, "process": "inference"}],
            "reason": "Unexpected file at /private/lock", "waiting_seconds": 0.5}
    scheduler = fake_scheduler({"llama": config}, runtime, historical, wait)
    payload = scheduler.catalog.status()
    profile = payload["profile_details"]["llama"]
    assert profile == scheduler.catalog.detail("llama") == scheduler.catalog.profiles()[0]
    assert profile["registered"] and profile["schedulable"] and not profile["resident"]
    assert profile["runtime_state"] == "waiting"
    assert profile["config_fingerprint"] == fingerprint(EngineManager.prepare(config))
    assert payload["model_scope"] == "last_successful_preflight"
    assert payload["model"]["source"] == "runtime_probe"
    assert payload["model"]["instance"]["pid"] == 1234
    assert payload["model"]["model_id"] is None
    assert "SECRET_API_KEY" not in json.dumps(payload)
    assert "/private/" not in json.dumps(payload)
    assert scheduler.last_used == 4
    with pytest.raises(KeyError):
        scheduler.catalog.detail("unregistered")


def test_catalog_capabilities_keep_legacy_strata_fields_and_describe_external():
    strata = StrataProfile(
        engine="strata", config_path="/private/strata.json", config_sha256="1" * 64,
        python_path="/private/python", server_path="/private/server.py", server_sha256="2" * 64,
        binary_sha256="3" * 64, switch_lock="/private/switch.lock", model_alias="strata",
        context_size=1024,
    )
    external = ServiceProfile(
        ServiceConfig("external", "https://example.invalid/tenant/v1", resource_group="remote"),
        "compatible", "remote", "org/model", 4096,
    )
    scheduler = fake_scheduler({"strata": strata, "remote": external}, blocked=True)
    native, remote = scheduler.catalog.profiles()
    assert native["reserved_tokens"] == 8 and native["vision"] is True
    assert native["capabilities"]["vision"] is None
    assert native["structured_output"] == {"constrained_decoding": False, "post_validate": True}
    assert native["capabilities"]["exact_token_count"] and not native["schedulable"]
    assert remote["model_alias"] == "org/model" and remote["runtime_state"] == "unknown"
    assert remote["schedulable"] and not remote["managed"] and not remote["resident"]
    assert remote["capabilities"] == capabilities(external)
    assert not remote["capabilities"]["exact_token_count"]
    assert not any(remote["capabilities"]["lifecycle"].values())


def test_managed_profile_widget_preserves_ids_and_attaches_external_without_lifecycle(monkeypatch):
    from lwb import scheduler as scheduler_module

    config = ServiceProfile(
        ServiceConfig("external", "https://example.invalid/tenant/v1", api_key_env="SECRET_API_KEY"),
        "compatible", "remote-id", "org/model", 4096, display_name="Remote model",
    )
    scheduler = fake_scheduler({"remote-id": config})
    monkeypatch.setattr(scheduler_module, "SCHEDULER", scheduler)
    profiles, metadata = LlamaWorkbenchManagedProfile.INPUT_TYPES()["required"]["profile"]
    assert profiles == ["remote-id"]
    assert "external" in metadata["tooltip"] and "unknown" in metadata["tooltip"]
    assert "example.invalid" not in repr(metadata) and "SECRET_API_KEY" not in repr(metadata)
    with pytest.raises(ValueError, match="not registered"):
        LlamaWorkbenchManagedProfile().connect("removed-profile")
    (backend,) = LlamaWorkbenchManagedProfile().connect("remote-id")
    assert backend.server_url == "https://example.invalid/tenant"
    assert backend.profile == "remote-id" and backend.model_name == "org/model"
    assert not backend.owned_by_workbench and backend.release_managed is None


def test_checkout_version_uses_git_revision_and_detects_modified_tracked_files(tmp_path, monkeypatch):
    (tmp_path / ".git").touch()  # Worktrees have a file here.
    (tmp_path / "pyproject.toml").write_text('[project] # test\nversion = "2.3.4"\n[tool.foo]\n')
    revision = "b" * 40
    monkeypatch.setenv("LWB_BUILD_REVISION", "a" * 40)

    def status(command, **options):
        assert command[0] == "git" and "--no-optional-locks" in command
        assert command[command.index("-C") + 1] == str(tmp_path)
        assert options["timeout"] > 0
        return subprocess.CompletedProcess(command, 0, stdout=(
            f"# branch.oid {revision}\n# branch.head main\n1 .M N... private/path\n"
        ))

    monkeypatch.setattr("lwb.version.subprocess.run", status)
    assert build_version(tmp_path) == {
        "api_version": "1", "plugin_version": "2.3.4", "git_revision": revision,
        "build": "local", "working_tree_dirty": True,
    }


def test_exported_plugin_does_not_misreport_parent_checkout(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
    monkeypatch.delenv("LWB_BUILD_REVISION", raising=False)
    monkeypatch.setattr("lwb.version.subprocess.run", lambda *_a, **_kw: pytest.fail("Unexpected Git"))
    baseline = {
        "api_version": "1", "plugin_version": "1.2.3", "git_revision": None,
        "build": "exported", "working_tree_dirty": None,
    }
    assert build_version(plugin) == baseline
    monkeypatch.setenv("LWB_BUILD_REVISION", "/private/credentials")
    assert build_version(plugin) == baseline
    monkeypatch.setenv("LWB_BUILD_REVISION", "A" * 64)
    assert build_version(plugin) == {**baseline, "git_revision": "a" * 64}


def test_catalog_reuses_startup_version_snapshot(monkeypatch):
    calls = []

    def read_version():
        calls.append(True)
        return {"api_version": "1", "plugin_version": "1.2.3"}

    monkeypatch.setattr("lwb.catalog.build_version", read_version)
    catalog = fake_scheduler({}).catalog
    response = catalog.status()
    assert response["api_version"] == response["version"]["api_version"]
    response["version"]["plugin_version"] = "changed"
    assert catalog.status()["version"]["plugin_version"] == "1.2.3"
    assert len(calls) == 1
