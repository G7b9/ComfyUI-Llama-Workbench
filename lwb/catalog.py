"""Filtered profile discovery and scheduler observations for the v1 API."""

from copy import deepcopy
import os
import re

from .engines import EngineManager, NInferProfile, fingerprint
from .strata import StrataProfile
from .version import API_VERSION, build_version


def capabilities(config):
    """Capabilities of the Workbench path for this configuration."""
    strata = isinstance(config, StrataProfile)
    ninfer = isinstance(config, NInferProfile)
    service = getattr(config, "engine", "llama.cpp") in {"script", "external"}
    managed = getattr(config, "managed", True)
    vision = None if strata else ninfer
    if service:
        vision = getattr(config, "vision", None)
    return {
        "chat_completions": True,
        "exact_token_count": not service or config.token_count_method == "apply_template",
        "vision": vision,
        "streaming": False,
        "request_cancellation": True,
        "structured_output": {
            "constrained_decoding": not (strata or service),
            "post_validate": not service,
        },
        "lifecycle": {
            "managed": managed,
            "load": managed,
            "unload": managed,
            "auto_start": managed and getattr(config, "auto_start", True),
            "auto_unload": managed and getattr(config, "auto_unload", True),
            "restart": False,
        },
    }


_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]{0,191}")
_TOKEN_METHODS = {
    "apply-template + tokenize",
    "NInfer responses/input_tokens (text + decoded media)",
    "Strata chat completions count_tokens",
}


def _model_alias(value):
    """Allow an administrator's public identifier, including org/model ids."""
    if not isinstance(value, str) or len(value) > 256:
        return None
    segments = value.split("/")
    if len(segments) > 1 and ":" in segments[0]:
        return None  # A URI or drive-letter path is not a public model alias.
    return value if all(_IDENTIFIER.fullmatch(segment) for segment in segments) else None


def _public_fields(mapping, identifiers=(), integers=()):
    if not isinstance(mapping, dict):
        return {}
    result = {
        name: mapping[name] for name in identifiers
        if name in mapping and (mapping[name] is None or
                                isinstance(mapping[name], str) and _IDENTIFIER.fullmatch(mapping[name]))
    }
    result.update({name: mapping[name] for name in integers
                   if name in mapping and (mapping[name] is None or type(mapping[name]) is int)})
    return result


def _historical_model(record, entries):
    if not isinstance(record, dict):
        return None
    model = _public_fields(
        record,
        identifiers=("engine", "config_fingerprint", "source", "model_id"),
        integers=("logical_context", "n_ctx", "input_tokens", "reserved_tokens",
                  "available_output_tokens"),
    )
    entry = entries.get(record["profile"]) if isinstance(record.get("profile"), str) else None
    if entry:
        model["profile"] = entry["id"]
        if record.get("model_id") == entry["model_alias"]:
            model["model_id"] = entry["model_alias"]
    if "model_id" in record:
        model.setdefault("model_id", None)
    # Public status keeps identity metadata, never runtime commands, file paths,
    # unvalidated backend errors, schema paths, or credentials from the journal.
    for name, id_fields, int_fields in (
        ("weight_identity", ("filename", "sha256", "manifest_filename", "manifest_sha256",
                             "model_alias"), ()),
        ("binary_identity", ("sha256",), ()),
        ("instance", ("kind", "start_ticks", "boot_id", "ownership", "container_id", "image_id",
                      "started_at", "unit", "invocation_id", "config_fingerprint"), ("pid",)),
        ("structured_output", ("strategy", "backend", "capability_source", "binary_sha256",
                              "original_schema_sha256", "generation_schema_sha256",
                              "output_validation", "generation_acceptance"), ()),
    ):
        if name in record:
            model[name] = _public_fields(record[name], id_fields, int_fields)
    counted = record.get("token_counting")
    if isinstance(counted, dict) and type(counted.get("available")) is bool:
        method = counted.get("method")
        model["token_counting"] = {
            "available": counted["available"],
            "method": method if isinstance(method, str) and method in _TOKEN_METHODS else None,
        }
    return model


def _public_gpu_wait(wait):
    if not isinstance(wait, dict):
        return None
    result = _public_fields(wait, ("prompt_id", "profile"))
    seconds = wait.get("waiting_seconds")
    if type(seconds) in (float, int):
        result["waiting_seconds"] = seconds
    reason = wait.get("reason")
    if isinstance(reason, str) and re.fullmatch(
        r"Shared GPU switch lock held by another process|GPU compute allocation: PID \d+, \d+ MiB"
        r"|GPU memory handoff incomplete: [\d\s]+ MiB", reason
    ):
        result["reason"] = reason
    else:
        result["reason"] = "Waiting for GPU resources"
    result["occupants"] = [
        _public_fields(occupant, ("process",), ("pid", "used_mib"))
        for occupant in wait.get("occupants", [])
    ]
    return result


class Catalog:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self._version = build_version()
        self.entries = {}
        for name, config in scheduler.profiles.items():
            policy = capabilities(config)
            engine = getattr(config, "engine", "llama.cpp")
            self.entries[name] = {
                "id": name,
                "display_name": getattr(config, "display_name", None) or name,
                "engine": engine,
                "protocol": "openai",
                "model_alias": _model_alias(getattr(config, "model_alias", None)),
                "logical_context": config.context_size,
                "configured": True,
                "registered": True,
                "managed": policy["lifecycle"]["managed"],
                "config_fingerprint": fingerprint(EngineManager.prepare(config)),
                "capabilities": policy,
                "reserved_tokens": 8 if engine == "strata" else 0,
                "structured_output": policy["structured_output"],
                # Legacy flag described admission in the managed multimodal path.
                "vision": True if engine == "strata" else policy["vision"],
                "token_counting": policy["exact_token_count"],
                "measurement_source": "administrator_configuration",
            }

    def detail(self, profile_id, runtime=None):
        entry = deepcopy(self.entries[profile_id])
        if runtime is None:
            runtime = self.scheduler.runtime_snapshot()
        resident = runtime.get("resident_profile") == profile_id
        state = runtime.get("profile_states", {}).get(profile_id)
        if state is None:
            state = "resident" if resident else "stopped" if entry["managed"] else "unknown"
        config = self.scheduler.profiles[profile_id]
        blocked = self.scheduler.blocked and getattr(config, "resource_group", "local") != "remote"
        can_schedule = self.scheduler.queue is not None and not blocked
        if entry["managed"] and not entry["capabilities"]["lifecycle"]["auto_start"]:
            can_schedule = can_schedule and resident
        return dict(entry, schedulable=can_schedule, runtime_state=state, resident=resident)

    def profiles(self, runtime=None):
        if runtime is None:
            runtime = self.scheduler.runtime_snapshot()
        return [self.detail(name, runtime) for name in self.entries]

    def status(self):
        scheduler = self.scheduler
        runtime = scheduler.runtime_snapshot()
        return {
            "api_version": API_VERSION,
            "version": self._version.copy(),
            "profiles": list(self.entries),
            "profile_details": {item["id"]: item for item in self.profiles(runtime)},
            "worker_pid": os.getpid(),
            "runtime": runtime,
            "model_scope": "last_successful_preflight",
            "model": _historical_model(scheduler.journal.meta("model"), self.entries),
            "gpu": {
                "blocked": scheduler.blocked,
                "block_reason": runtime.get("block_reason") or (
                    "lease_quarantined" if scheduler.blocked else None
                ),
                "waiting": _public_gpu_wait(scheduler.gpu_wait),
            },
            "policy": {
                "max_text_batch_when_images_wait": 1,
                "idle_seconds": scheduler.idle_seconds,
                "cancel_running": "drain_in_flight",
            },
        }
