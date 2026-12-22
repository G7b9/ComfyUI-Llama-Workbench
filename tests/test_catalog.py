import json
from types import SimpleNamespace

import pytest

from lwb.catalog import Catalog, capabilities
from lwb.engines import EngineManager, fingerprint
from lwb.nodes import LlamaWorkbenchManagedProfile
from lwb.scheduler import ManagedServerProfile
from lwb.services import ServiceConfig, ServiceProfile
from lwb.strata import StrataProfile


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
