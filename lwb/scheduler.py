"""Durable text jobs executed by the *native ComfyUI prompt worker*.

No HTTP handler loads a model. A job is one output node, so the native queue
provides FIFO arbitration with image graphs for the entire inference lifetime.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import heapq
import ipaddress
import json
import math
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import threading
import time
import uuid

import requests

from .backend import ServerBackend
from .structured import (StructuredOutputError, check_local_schema, prepare, validate_response, walk, pointer)
from .process import OWNED_SERVER, ServerLaunchConfig, ServerLaunchError, ServerStartupTimeout, process_identity, process_observation
from .engines import EngineManager, ExecutionGate, NInferProfile, container_dead, fingerprint, gpu_clear, GPUOccupied, gpu_occupants, verify_model_metadata
from .strata import StrataProfile, strata_dead
from .services import ServiceProfile, parse_service_profiles, probe_model, script_observation

NODE = "LlamaWorkbench_QueuedText"
TERMINAL = {"completed", "failed", "cancelled", "result_unknown"}
OP_TERMINAL = TERMINAL | {"ready"}
WORKFLOW_DEFAULT_OUTPUT_TOKENS = 4096


class CancelledBeforeInference(Exception):
    """Targeted cancellation observed before any generation submission."""


class LifecycleConflict(ValueError):
    pass


class CapabilityError(ValueError):
    def __init__(self, path, response):
        super().__init__(f"Capability probe {path}: HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError:
            body = response.text
        self.detail = {
            "kind": "capability_http",
            "endpoint": path,
            "status": response.status_code,
            "body": body,
        }


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def profile_digest_config(config):
    """Keep the pre-engine llama profile identity for newly-added inert defaults."""
    value = asdict(config)
    if not value.get("structured_output_keywords"):
        value.pop("structured_output_keywords", None)
    if value.get("engine", "llama.cpp") == "llama.cpp":
        for field, default in {"engine": "llama.cpp", "switch_lock": "", "model_sha256": "",
                "binary_sha256": "", "mmproj_sha256": "", "api_key_env": "", "model_alias": "",
                }.items():
            if value.get(field) == default:
                value.pop(field, None)
    return value


def validate_payload(payload, allow_media=False):
    if not isinstance(payload, dict):
        raise ValueError("body must be an object")
    allowed = {
        "messages",
        "temperature",
        "max_tokens",
        "chat_template_kwargs",
        "response_format",
        "structured_output_mode",
        "input_tokens",
    }
    if set(payload) - allowed:
        raise ValueError("unsupported fields: " + ", ".join(sorted(set(payload) - allowed)))
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    for message in messages:
        if not isinstance(message, dict) or set(message) - {"role", "content", "name"}:
            raise ValueError("supported message fields: role, content, name")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("supported roles: system, user, assistant")
        content = message.get("content")
        if isinstance(content, list):
            if allow_media and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
                continue
            if not content or any(
                not isinstance(p, dict)
                or set(p) != {"type", "text"}
                or p["type"] != "text"
                or not isinstance(p["text"], str)
                for p in content
            ):
                raise ValueError("text endpoint supports only text content parts")
        elif not isinstance(content, str):
            raise ValueError("message content must be text or text parts")
        if "name" in message and not isinstance(message["name"], str):
            raise ValueError("message name must be a string")
    if allow_media:
        from .multimodal import has_media, ninfer_count_body
        if has_media(messages):
            ninfer_count_body(payload)
    temperature = payload.get("temperature", 0.7)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be finite and in [0, 2]")
    maximum = payload.get("max_tokens")
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("max_tokens must be an explicit positive integer")
    if "input_tokens" in payload and (
        type(payload["input_tokens"]) is not int or payload["input_tokens"] < 0
    ):
        raise ValueError("input_tokens must be a nonnegative integer assertion")
    if "chat_template_kwargs" in payload and not isinstance(payload["chat_template_kwargs"], dict):
        raise ValueError("chat_template_kwargs must be an object")
    mode = payload.get("structured_output_mode", "enforce")
    if not isinstance(mode, str) or mode not in {"enforce", "post_validate"}:
        raise ValueError("structured_output_mode must be enforce or post_validate")
    fmt = payload.get("response_format")
    if "structured_output_mode" in payload and (not isinstance(fmt, dict) or fmt.get("type") != "json_schema"):
        raise ValueError("structured_output_mode requires json_schema")
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") not in {
            "text",
            "json_object",
            "json_schema",
        }:
            raise ValueError("unsupported response_format")
        if fmt["type"] == "json_schema":
            schema = fmt.get("json_schema")
            if (
                set(fmt) != {"type", "json_schema"}
                or not isinstance(schema, dict)
                or set(schema) - {"name", "description", "schema", "strict"}
            ):
                raise ValueError("invalid json_schema envelope")
            if (
                not isinstance(schema.get("name"), str)
                or not schema["name"]
                or not isinstance(schema.get("schema"), dict)
            ):
                raise ValueError("json_schema requires name and schema object")
            if "strict" in schema and type(schema["strict"]) is not bool:
                raise ValueError("json_schema.strict must be boolean")
            try:
                check_local_schema(schema["schema"])
            except StructuredOutputError:
                raise
            except Exception as exc:
                raise ValueError("invalid JSON schema") from exc
        elif set(fmt) != {"type"}:
            raise ValueError("unexpected response_format fields")
    canonical(payload)  # reject NaN and non-JSON template values
    return payload


@dataclass(frozen=True, slots=True)
class ManagedServerProfile(ServerLaunchConfig):
    """Administrator-only scheduling policy; never read from an HTTP payload."""

    startup_timeout_seconds: float = 600.0
    engine: str = "llama.cpp"
    switch_lock: str = ""
    model_sha256: str = ""
    binary_sha256: str = ""
    mmproj_sha256: str = ""
    api_key_env: str = ""
    model_alias: str = ""
    structured_output_keywords: tuple[str, ...] = ()

    def __post_init__(self):
        ServerLaunchConfig.__post_init__(self)
        from .structured import check_capability_config
        check_capability_config(self)
        if self.engine != "llama.cpp":
            raise ValueError("llama.cpp profile engine must be llama.cpp")
        if self.model_alias and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", self.model_alias):
            raise ValueError("model_alias must be a bounded identifier")
        if self.model_path.endswith(".ninfer"):
            raise ValueError(".ninfer weights require engine=ninfer, not the GGUF launcher")
        if self.switch_lock and not Path(self.switch_lock).is_absolute():
            raise ValueError("switch_lock must be absolute")
        for name in ("model_sha256", "binary_sha256", "mmproj_sha256"):
            value = getattr(self, name)
            if value and not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError(f"{name} must be SHA256")
        value = self.startup_timeout_seconds
        if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 1800:
            raise ValueError("startup_timeout_seconds must be a finite number in [1, 1800]")


# Each option takes exactly one value. These are the explicitly supported
# managed-profile variants, not a claim that every llama.cpp build supports them.
CUSTOM_OPTION_VALUES = {
    "--spec-type": {"draft-mtp"},
    "--spec-draft-type-k": {"turbo3", "turbo4"},
    "--spec-draft-type-v": {"turbo3", "turbo4"},
    "--fit": {"on", "off"},
}


def load_profiles():
    """Only administrator-installed profiles can choose executable or argv."""
    filename = os.environ.get("LWB_PROFILES_FILE")
    if not filename:
        return {}
    raw = json.loads(Path(filename).read_text())
    if not isinstance(raw, dict):
        raise ValueError("LWB_PROFILES_FILE must contain an object")
    profiles = {}
    if set(raw) == {"services", "profiles"} and all(
        isinstance(group, dict) and all(isinstance(item, dict) for item in group.values())
        for group in raw.values()
    ):
        profiles = parse_service_profiles(raw["services"], raw["profiles"])
        raw = raw["profiles"]
    from .process import _parse_extra_args

    for name, value in raw.items():
        if name in profiles:
            continue
        if not isinstance(value, dict):
            raise ValueError("profile must be an object")
        if value.get("engine") == "strata":
            profiles[name] = StrataProfile(**value)
            continue
        if value.get("engine") == "ninfer":
            profiles[name] = NInferProfile(**value)
            continue
        config = ManagedServerProfile(**value)
        if config.host not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("managed llama-server profiles must bind loopback")
        # Explicit build flags with fixed arity; no lifecycle/context override,
        # verbose prompt logging, external URL loading, or executable injection.
        args = _parse_extra_args(config.extra_args)
        allowed = {
            "--flash-attn",
            "--cache-type-k",
            "--cache-type-v",
            "--batch-size",
            "--ubatch-size",
            "--threads",
            "--threads-batch",
            "--chat-template",
            "--reasoning-format",
            "--spec-draft-n-max",
            *CUSTOM_OPTION_VALUES,
        }
        seen = set()
        while args:
            flag = args.pop(0)
            if flag not in allowed or not args or args[0].startswith("--"):
                raise ValueError(f"unsupported or incomplete explicit build option: {flag}")
            if flag in seen:
                raise ValueError(f"duplicate explicit build option: {flag}")
            seen.add(flag)
            argument = args.pop(0)
            if flag in CUSTOM_OPTION_VALUES and argument not in CUSTOM_OPTION_VALUES[flag]:
                raise ValueError(
                    f"unsupported value for {flag}; allowed: {sorted(CUSTOM_OPTION_VALUES[flag])}"
                )
            if flag == "--spec-draft-n-max" and (
                not re.fullmatch(r"[0-9]+", argument) or not 1 <= int(argument) <= 64
            ):
                raise ValueError("--spec-draft-n-max must be an integer in [1, 64]")
        profiles[name] = config
    locks = {p.switch_lock for p in profiles.values() if p.switch_lock}
    if len(locks) > 1:
        raise ValueError("All engines must share one switch_lock")
    return profiles


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"


def definitely_dead(identity):
    if not identity:
        return False
    if identity.get("kind") == "strata":
        return strata_dead(identity)
    if identity.get("kind") == "docker":
        return container_dead(identity)
    if identity.get("kind") == "script":
        return script_observation(identity) == "stopped"
    boot = boot_id()
    if boot != "unknown" and identity.get("boot_id") not in (None, "unknown", boot):
        return True
    return process_observation(identity) == "stopped"


class Journal:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, owner TEXT, digest TEXT, record TEXT)"
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()

    def get(self, request_id, owner=None):
        with self.lock:
            row = self.db.execute(
                "SELECT owner,record FROM requests WHERE id=?", (request_id,)
            ).fetchone()
            if not row or (owner is not None and row[0] != owner):
                raise KeyError(request_id)
            return json.loads(row[1])

    def update(self, request_id, **changes):
        with self.lock, self.db:
            record = self.get(request_id)
            record.update(changes, updated_at=time.time())
            self.db.execute(
                "UPDATE requests SET record=? WHERE id=?", (canonical(record), request_id)
            )
            return record

    def create(self, request_id, owner, digest, compatible_digests=(), initial=None):
        with self.lock, self.db:
            row = self.db.execute(
                "SELECT owner,digest,record FROM requests WHERE id=?", (request_id,)
            ).fetchone()
            if row:
                if row[0] != owner or row[1] not in {digest, *compatible_digests}:
                    raise ValueError("request_id already exists with different owner or payload")
                return json.loads(row[2]), False
            record = dict(
                request_id=request_id,
                state="accepted",
                created_at=time.time(),
                updated_at=time.time(),
                cancel_requested=False,
            )
            if initial:
                record.update(initial)
            self.db.execute(
                "INSERT INTO requests VALUES (?,?,?,?)",
                (request_id, owner, digest, canonical(record)),
            )
            return record, True

    def meta(self, key, value=...):
        with self.lock, self.db:
            if value is not ...:
                self.db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, canonical(value))
                )
                return value
            row = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def recover(self):
        with self.lock:
            for (rid,) in self.db.execute("SELECT id FROM requests").fetchall():
                record = self.get(rid)
                terminal = OP_TERMINAL if record.get("operation") else TERMINAL
                if record["state"] not in terminal:
                    self.update(
                        rid,
                        state="result_unknown",
                        error={
                            "kind": "worker_restart",
                            "message": "Not replayed; original execution outcome is unknown",
                        },
                    )


def check_native_interrupt():
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


class Scheduler:
    def __init__(
        self, journal, profiles, server=OWNED_SERVER, release_models=None, idle_seconds=30
    ):
        self.journal = journal
        self.profiles = profiles
        self.server = server
        self.engine = EngineManager(server)
        self.release_models = release_models or (lambda: None)
        self.idle_seconds = idle_seconds
        self.gpu_wait_seconds = float(os.environ.get("LWB_GPU_WAIT_SECONDS", "0"))
        if not math.isfinite(self.gpu_wait_seconds) or self.gpu_wait_seconds < 0:
            raise ValueError("LWB_GPU_WAIT_SECONDS must be finite and nonnegative")
        self.gpu_wait = None
        locks = {getattr(p, "switch_lock", "") for p in profiles.values()} - {""}
        if len(locks) > 1:
            raise ValueError("profiles must share one GPU switch_lock")
        self.gpu = ExecutionGate(next(iter(locks), None))
        self.engine.coordinate_gpu = bool(locks)
        self.lock = threading.RLock()
        self.payloads = {}
        self.queue = None
        self.last_used = 0.0
        self.lease_owner = None
        prior_lease = journal.meta("lease")
        self.blocked = bool(prior_lease)
        self._instance = None
        self._activity = None
        self._active_operation = None
        self._profile_errors = set()
        self._prior_profile = prior_lease.get("profile") if prior_lease else None
        journal.recover()
        self.reconcile()

    def runtime_snapshot(self):
        instance = self._instance
        activity = self._activity
        waiting = self.gpu_wait
        with self.lock:
            pending = [job[1] for job in self.payloads.values()]
        states = {name: "unknown" for name, config in self.profiles.items()
                  if not getattr(config, "managed", True)}
        states.update({name: "error" for name in self._profile_errors.copy()})
        states.update({name: "waiting" for name in pending})
        resident = None
        remaining = None
        timeout = self.idle_seconds
        if self._prior_profile and self.blocked:
            states[self._prior_profile] = "unknown"
        if activity:
            states[activity[0]] = activity[1]
        if waiting and waiting.get("profile"):
            states[waiting["profile"]] = "waiting"
        if instance:
            profile = instance["profile"]
            phase = instance["phase"]
            auto_unload, timeout = self._idle_policy(profile)
            observed = self.engine.runtime_observation(instance["identity"])
            if phase == "unloading":
                states[profile] = phase
            elif self.blocked or (phase == "resident" and observed == "unknown"):
                states[profile] = "unknown"
            elif observed == "stopped":
                states[profile] = "stopped"
            elif phase == "resident":
                resident = profile
                states[profile] = "busy" if activity == (profile, "busy") else "resident"
                if auto_unload and not self.gpu.depth and self.last_used:
                    remaining = round(max(0, timeout - (time.monotonic() - self.last_used)), 1)
            else:
                states[profile] = phase
        active_profile = activity[0] if activity else waiting.get("profile") if waiting else None
        current_profile = active_profile or (instance and instance["profile"]) or self._prior_profile
        config = self.profiles.get(current_profile)
        state = states.get(active_profile) or (states.get(current_profile) if instance else None)
        return {
            "state": "unknown" if self.blocked and not active_profile else state or ("waiting" if pending or waiting else "idle"),
            "resident_profile": resident,
            "instance_id": instance["id"] if resident else None,
            "active_profile": active_profile,
            "engine": getattr(config, "engine", "llama.cpp") if config else None,
            "managed": getattr(config, "managed", True) if config else None,
            "active_requests": int(bool(activity and activity[1] == "busy")),
            "queued_requests": len(pending),
            "idle_timeout_seconds": timeout,
            "idle_remaining_seconds": remaining,
            "block_reason": "gpu_quarantined" if self.blocked else ("waiting_for_gpu" if waiting else None),
            "profile_states": states,
        }

    def refresh_runtime(self):
        instance = self._instance
        if instance:
            self.engine.refresh_runtime(instance["identity"])

    def _idle_policy(self, profile):
        config = self.profiles.get(profile)
        timeout = getattr(config, "idle_timeout", None)
        return getattr(config, "auto_unload", True), self.idle_seconds if timeout is None else timeout

    def _clear_lease(self):
        self.lease_owner = None
        self._instance = None
        self._prior_profile = None
        self.journal.meta("lease", None)
        self.gpu.unpin()

    def _acknowledge_dead_instance(self):
        instance = self._instance
        if not instance or self.engine.runtime_observation(instance["identity"]) != "stopped":
            return False
        try:
            self.engine.acknowledge_dead(self.lease_owner)
        except Exception:
            self.blocked = True
            raise
        self._clear_lease()
        return True

    def reconcile(self):
        if not self.gpu.acquire(blocking=False):
            return {"blocked": self.blocked, "lease": self.journal.meta("lease")}
        try:
            lease = self.journal.meta("lease")
            if self.lease_owner:
                try:
                    self.engine.status()  # reap child; Docker uses daemon identity instead
                except ServerLaunchError:
                    # A removed container can be proven absent below. An unavailable
                    # daemon cannot: definitely_dead stays false in that case.
                    pass
            if self.blocked and lease and definitely_dead(lease.get("identity")):
                if self.lease_owner:
                    self.engine.acknowledge_dead(self.lease_owner)
                self._clear_lease()
                self.blocked = False
            elif self.blocked:
                self.gpu.pin()
            return {"blocked": self.blocked, "lease": self.journal.meta("lease")}
        finally:
            self.gpu.release()

    def submit(self, owner, profile, payload, request_id=None, count_only=False,
               cancel_before_enqueue=False, expected_fingerprint=None):
        if profile not in self.profiles:
            raise ValueError("unknown administrator profile")
        config = self.profiles[profile]
        if expected_fingerprint is not None and fingerprint(EngineManager.prepare(config)) != expected_fingerprint:
            raise ValueError("profile configuration differs from the expected fingerprint")
        validate_payload(payload, allow_media=isinstance(config, (NInferProfile, StrataProfile))
                         or (isinstance(config, ServiceProfile) and config.vision is True))
        rid = str(uuid.uuid4()) if request_id is None else request_id
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", rid):
            raise ValueError("invalid request_id")
        key = [profile, profile_digest_config(self.profiles[profile]), payload]
        if count_only:
            key.append("count_tokens")
        digest = hashlib.sha256(
            canonical(key).encode()
        ).hexdigest()
        full_key = [profile, asdict(self.profiles[profile]), payload]
        if count_only:
            full_key.append("count_tokens")
        full_digest = hashlib.sha256(canonical(full_key).encode()).hexdigest()
        initial = {"profile": profile, "count_only": count_only}
        if cancel_before_enqueue:
            initial.update(state="cancelled", cancellation="before_enqueue", cancel_requested=True)
        with self.lock:
            record, created = self.journal.create(rid, owner, digest, (full_digest,), initial=initial)
            if not created:
                return self.cancel(owner, rid) if cancel_before_enqueue else record
            if cancel_before_enqueue:
                return record
            if self.blocked and getattr(config, "resource_group", None) != "remote":
                return self.journal.update(rid, state="failed", profile=profile, count_only=count_only, error={"kind": "gpu_quarantined"})
            if self.queue is None:
                return self.journal.update(rid, state="failed", profile=profile, count_only=count_only, error={"kind": "queue_unavailable"})
            self._enqueue(rid, owner, profile, json.loads(canonical(payload)))
            return self.journal.get(rid)

    def _enqueue(self, rid, owner, profile, payload):
        self.payloads[rid] = (owner, profile, payload)
        prompt = {"1": {"class_type": NODE, "inputs": {"request_id": rid}}}
        # Append after all currently pending native jobs, even explicit priorities.
        with self.queue.mutex:
            priority = max([0] + [item[0] + 1 for item in self.queue.queue])
            self.journal.update(rid, state="queued", prompt_id="lwb-" + rid)
            try:
                self.queue.put((priority, "lwb-" + rid, prompt, {}, ["1"], {}))
            except Exception:
                self.payloads.pop(rid, None)
                self.journal.update(rid, state="result_unknown", error={"kind": "enqueue_uncertain"})
                raise

    def cancel(self, owner, rid):
        with self.lock:
            record = self.journal.get(rid, owner)
            if record["state"] in TERMINAL:
                return record
            # A dequeued node checks the journal before starting, closing the race.
            if record["state"] in {"accepted", "queued", "waiting_for_gpu"}:
                if self.queue is not None:
                    self.queue.delete_queue_item(lambda item: item[1] == "lwb-" + rid)
                self.payloads.pop(rid, None)
                return self.journal.update(
                    rid, state="cancelled", cancellation="queue", cancel_requested=True
                )
            mode = "wait_for_start" if record["state"] == "starting" else "drain_in_flight"
            return self.journal.update(rid, cancel_requested=True, cancellation=mode)

    def operation(self, owner, operation_id):
        if not re.fullmatch(r"[a-f0-9]{64}", operation_id):
            raise KeyError(operation_id)
        record = self.journal.get("@" + operation_id, owner)
        return {key: record[key] for key in (
            "operation_id", "operation", "profile", "mode", "state", "created_at", "updated_at", "result", "error",
        ) if key in record}

    def submit_operation(self, owner, profile, action, request_id=None, mode=None):
        config = self.profiles[profile]
        if not getattr(config, "managed", True):
            raise LifecycleConflict("external service lifecycle is managed independently")
        if request_id is not None and (not isinstance(request_id, str)
                                       or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id)):
            raise ValueError("invalid request_id")
        key = [action, profile, mode]
        digest = hashlib.sha256(canonical(key).encode()).hexdigest()
        with self.lock:
            if action == "load" and request_id is None:
                for queued_id, (job_owner, job_profile, job_payload) in self.payloads.items():
                    if (job_owner, job_profile, job_payload) == (owner, profile, "load"):
                        return self.operation(owner, queued_id[1:])
                active = self._active_operation
                if active and active[1:] == (owner, profile, "load"):
                    return self.operation(owner, active[0][1:])
            operation_id = hashlib.sha256(canonical([owner, request_id or str(uuid.uuid4())]).encode()).hexdigest()
            rid = "@" + operation_id
            try:
                self.journal.get(rid, owner)
            except KeyError:
                instance = self._instance
                target = instance["id"] if instance and instance["profile"] == profile else None
                if action == "unload" and mode == "if_idle" and target and self.gpu.depth:
                    raise LifecycleConflict("model is in use or changing state")
            else:
                target = None  # Existing operation keeps its original instance target.
            record, created = self.journal.create(rid, owner, digest, initial={
                "operation_id": operation_id, "operation": action, "profile": profile,
                "mode": mode, "target_instance_id": target,
            })
            if created:
                if self.blocked:
                    self.journal.update(rid, state="failed", error={"kind": "gpu_quarantined"})
                elif action == "unload" and target is None:
                    self.journal.update(rid, state="completed", result={"released": False})
                elif self.queue is None:
                    self.journal.update(rid, state="failed", error={"kind": "queue_unavailable"})
                else:
                    self._enqueue(rid, owner, profile, action)
            return self.operation(owner, operation_id)

    def job_resource_group(self, rid):
        if not rid:
            return None
        record = self.journal.get(rid)
        config = self.profiles.get(record.get("profile"))
        return config.resource_group if isinstance(config, ServiceProfile) and not config.managed else None

    def run_operation(self, rid, owner, profile, action, record):
        backend = None
        try:
            if self.blocked:
                raise ServerLaunchError("GPU lease quarantined")
            if action == "unload":
                instance = self._instance
                if not instance or instance["id"] != record["target_instance_id"]:
                    return self.journal.update(rid, state="completed", result={"released": False})
                self.journal.update(rid, state="unloading")
                self.release()
                return self.journal.update(rid, state="completed", result={"released": True})
            config = self.engine.prepare(self.profiles[profile])
            prior = self._instance
            backend, _ = self._start_managed(profile, config, "preload", owner, rid, explicit=True)
            try:
                self._model_metadata(config, backend)
            except Exception:
                self._instance = {**self._instance, "phase": "unknown"}
                if not prior or prior["id"] != self._instance["id"]:
                    try:
                        self.release()
                    except Exception:
                        logging.warning("[Llama Workbench] Failed to release an unverified instance")
                raise
            self._mark_resident()
            return self.journal.update(rid, state="ready", result={"instance_id": self._instance["id"]})
        except Exception as exc:
            if isinstance(exc, ServerStartupTimeout):
                self.blocked = True
            self._handle_start_failure(profile)
            return self.journal.update(rid, state="failed", error={
                "kind": type(exc).__name__, "message": str(exc) if isinstance(exc, (ValueError, ServerLaunchError))
                else "Lifecycle operation failed",
                "lease_retained": self.blocked,
            })
        finally:
            if isinstance(backend, ServerBackend):
                backend._session.close()
            self._active_operation = None
            if action == "load":
                self.last_used = time.monotonic()

    def release(self):
        if self.blocked:
            raise RuntimeError(
                "GPU lease quarantined: reconcile the unknown request before any model load"
            )
        if self.lease_owner:
            if self._instance:
                self._instance = {**self._instance, "phase": "unloading"}
            try:
                self.engine.stop(lease_owner=self.lease_owner)
            except Exception:
                self.blocked = True
                if self._instance:
                    self._instance = {**self._instance, "phase": "unknown"}
                raise
            self._clear_lease()

    def before_graph(self, prompt):
        if self.blocked:
            raise RuntimeError("GPU lease quarantined; no automatic replay or model load")
        has_job = any(n.get("class_type") == NODE for n in prompt.values())
        if has_job and len(prompt) != 1:
            raise RuntimeError("Managed text jobs must be standalone queue items")
        if not has_job:
            client_nodes = {
                "LlamaWorkbench_Connection", "LlamaWorkbench_Chat", "LlamaWorkbench_ChatSettings",
                "LlamaWorkbench_ChatDisplay", "LlamaWorkbench_Prompt", "LlamaWorkbench_SkillLoader",
                "LlamaWorkbench_ManagedProfile", "LlamaWorkbench_Seed", "LoadImage",
            }
            pure_client = all(node.get("class_type") in client_nodes for node in prompt.values())
            used_profiles = [node.get("inputs", {}).get("profile") for node in prompt.values()
                             if node.get("class_type") == "LlamaWorkbench_ManagedProfile"]
            instance = self._instance
            if (pure_client and instance and used_profiles and self.lease_owner in {"preload", "workflow"}
                    and all(profile == instance["profile"] for profile in used_profiles)):
                return
            self.release()
            if self.gpu.filename and not pure_client:
                self.release_models()
                gpu_clear()

    def install_queue_fairness(self):
        original_put = self.queue.put

        def fair_put(item):
            with self.queue.mutex:
                # Preserve native ordering except while managed text is queued.
                # During that window append arrivals, preventing either class
                # from starving the other through repeated front submissions.
                pending_text = any(str(job[1]).startswith("lwb-") for job in self.queue.queue)
                if pending_text or str(item[1]).startswith("lwb-"):
                    item = (max([item[0]] + [job[0] + 1 for job in self.queue.queue]), *item[1:])
                return original_put(item)

        self.queue.put = fair_put
        original_get = self.queue.get
        last_kind = None

        def fair_get(*args, **kwargs):
            nonlocal last_kind
            with self.queue.mutex:
                # Existing text backlog must not delay an arriving image by an
                # unbounded batch. Alternate classes when both are waiting.
                text_jobs = [j for j in self.queue.queue if str(j[1]).startswith("lwb-")]
                image_jobs = [j for j in self.queue.queue if not str(j[1]).startswith("lwb-")]
                if text_jobs and image_jobs:
                    if last_kind is None:
                        candidates = [min(self.queue.queue)]
                    else:
                        candidates = image_jobs if last_kind == "text" else text_jobs
                    selected = min(candidates)
                    self.queue.queue.remove(selected)
                    priority = min(j[0] for j in self.queue.queue) - 1
                    self.queue.queue.append((priority, *selected[1:]))
                    heapq.heapify(self.queue.queue)
                result = original_get(*args, **kwargs)
                if result is not None:
                    last_kind = "text" if str(result[0][1]).startswith("lwb-") else "image"
                return result

        self.queue.get = fair_get

    def wait_for_gpu(self, rid, prompt_id=None):
        """Wait outside the gate, so API submissions and cancellation remain responsive."""
        started = time.monotonic()
        record = self.journal.get(rid) if rid else {}
        operation = record.get("operation")
        terminal = OP_TERMINAL if operation else TERMINAL
        external = self.job_resource_group(rid)
        try:
            while True:
                if rid and self.journal.get(rid)["state"] in terminal:
                    return False
                if not rid:
                    check_native_interrupt()
                if self.blocked:
                    raise ServerLaunchError("GPU lease quarantined")
                if self.gpu.acquire(blocking=False):
                    try:
                        if self.gpu.filename and not self.lease_owner and not external and operation != "unload":
                            self.release_models()
                            gpu_clear()
                        if not rid:
                            check_native_interrupt()
                    except GPUOccupied as exc:
                        reason = str(exc)
                        self.gpu.release()
                    except BaseException:
                        self.gpu.release()
                        raise
                    else:
                        if rid:
                            with self.lock:
                                if self.journal.get(rid)["state"] in terminal:
                                    self.gpu.release()
                                    return False
                                self.journal.update(rid, state="queued", gpu_wait=None)
                        return True
                else:
                    reason = "Shared GPU switch lock held by another process"
                elapsed = time.monotonic() - started
                self.gpu_wait = {"prompt_id": prompt_id, "reason": reason, "waiting_seconds": round(elapsed, 1),
                                 "profile": record.get("profile"),
                                 "occupants": gpu_occupants()}
                if rid:
                    with self.lock:
                        if self.journal.get(rid)["state"] in terminal:
                            return False
                        self.journal.update(rid, state="waiting_resource" if operation else "waiting_for_gpu",
                                            gpu_wait=self.gpu_wait)
                if self.gpu_wait_seconds and elapsed >= self.gpu_wait_seconds:
                    if rid:
                        with self.lock:
                            if self.journal.get(rid)["state"] not in terminal:
                                self.payloads.pop(rid, None)
                                self.journal.update(rid, state="failed", error={"kind": "gpu_wait_timeout", "message": reason})
                    raise ServerLaunchError("GPU wait timeout: " + reason)
                time.sleep(0.5)
        finally:
            self.gpu_wait = None

    def idle_release(self):
        # Called by a daemon; never stop an in-flight job or unknown execution.
        if self.blocked:
            self.reconcile()
            return
        if not self.lease_owner:
            return
        if not self.gpu.acquire(blocking=False):
            return
        try:
            instance = self._instance
            auto_unload, timeout = self._idle_policy(instance["profile"] if instance else None)
            if self._acknowledge_dead_instance():
                return
            if (
                not self.blocked
                and self.lease_owner
                and auto_unload
                and time.monotonic() - self.last_used >= timeout
            ):
                self.release()
        finally:
            self.gpu.release()

    def _start_managed(self, profile, config, preferred_owner, owner, rid=None, *, explicit=False, count_only=False):
        if self.blocked:
            raise ServerLaunchError("GPU lease quarantined")
        self._acknowledge_dead_instance()
        prior = self._instance
        reuse = bool(self.lease_owner and (explicit or self.lease_owner in {preferred_owner, "preload"})
                     and prior and prior["profile"] == profile
                     and self.engine.is_running_for(config))
        if isinstance(config, ServiceProfile) and not (reuse or explicit or config.auto_start):
            raise ServerLaunchError("Automatic startup disabled; load this profile first")
        if not reuse:
            if self.lease_owner:
                self.release()
            self.release_models()
            self.lease_owner = preferred_owner
            self._instance = {"id": uuid.uuid4().hex, "profile": profile, "identity": None, "phase": "starting"}
        self._profile_errors.discard(profile)
        self.gpu.pin()

        def identity(value):
            lease = {"owner": owner, "profile": profile, "instance_id": self._instance["id"], "identity": value}
            if rid:
                lease["request_id"] = rid
            self.journal.meta("lease", lease)
            self._instance = {**self._instance, "identity": value}

        def identified(value):
            identity(value)
            if self._instance["phase"] == "starting":
                self._instance = {**self._instance, "phase": "loading"}
                if explicit:
                    self.journal.update(rid, state="loading")
            if rid and not explicit:
                self.journal.update(rid, instance=value, pid=value.get("pid"))

        # Persist the generation before asking an adapter to spawn anything.
        identity(self._instance["identity"] or {"boot_id": boot_id()})
        start_options = {}
        if isinstance(config, StrataProfile):
            start_options.update(gate_fd=self.gpu.file.fileno(), count_only=count_only)
        if isinstance(config, ServiceProfile) and self.gpu.file:
            start_options["gate_fd"] = self.gpu.file.fileno()
        backend = self.engine.start(
            config, wait_seconds=getattr(config, "startup_timeout_seconds", 600),
            timeout_seconds=3600, lease_owner=self.lease_owner, retain_on_timeout=True,
            validate_custom_options=True, on_identity=identified,
            on_spawn=lambda pid: identified(process_identity(pid) or {"pid": pid, "boot_id": boot_id()}),
            **start_options,
        )
        identity(self.engine.identity(process_identity, boot_id))
        if self._instance["phase"] == "starting":
            self._instance = {**self._instance, "phase": "loading"}
        if explicit and self._instance["phase"] != "resident":
            self.journal.update(rid, state="loading")
        return backend, self.lease_owner

    def _mark_resident(self):
        if self._instance:
            self._instance = {**self._instance, "phase": "resident"}

    def _handle_start_failure(self, profile):
        self._profile_errors.add(profile)
        if self.blocked or not self._instance or self._instance["profile"] != profile:
            return
        if self._instance["phase"] != "resident":
            if self.engine.no_instance_created(self.lease_owner):
                self._clear_lease()
            elif self._instance["phase"] in {"starting", "loading"}:
                self._instance = {**self._instance, "phase": "error"}

    @staticmethod
    def _json(session, base, path, body=None, timeout=30):
        response = (
            session.get(base + path, timeout=timeout, allow_redirects=False)
            if body is None
            else session.post(base + path, json=body, timeout=timeout, allow_redirects=False)
        )
        if not response.ok:
            raise CapabilityError(path, response)
        return response.json()

    def infer(self, backend, payload, on_preflight=lambda info: None, *, config=None):
        prepared = []
        from .multimodal import has_media
        info = self.preflight(backend, payload, multimodal=has_media(payload["messages"]), prepared=prepared,
                              config=config)
        on_preflight(info)
        body = {k: v for k, v in prepared[0].items() if k != "input_tokens"}
        body.update(model=info["model_id"], stream=False)
        # One submission, one endpoint, no compatibility retry under any error.
        response = backend._session.post(
            backend.server_url + "/v1/chat/completions", json=body,
            timeout=backend.timeout_seconds, allow_redirects=False,
        )
        return response, info

    def _model_metadata(self, config, backend):
        if isinstance(config, ServiceProfile):
            model_id, actual_ctx = probe_model(config, backend)
            return model_id, actual_ctx, {}
        models = self._json(backend._session, backend.server_url, "/v1/models")
        props = self._json(backend._session, backend.server_url, "/props")
        model_id, actual_ctx = verify_model_metadata(config, models, props, expected_context=backend.context_size)
        return model_id, actual_ctx, props

    def preflight(self, backend, payload, multimodal=False, prepared=None, count_only=False,
                  config=None, fit_output=False):
        session = backend._session  # trust_env=False, including SOCKS proxies
        base = backend.server_url
        config = self.engine.config if config is None else config
        try:
            model_id, actual_ctx, props = self._model_metadata(config, backend)
        except Exception:
            if getattr(config, "managed", True) and self._instance:
                self._instance = {**self._instance, "phase": "unknown"}
            raise
        generic = isinstance(config, ServiceProfile)
        if generic:
            if (payload.get("response_format") or {}).get("type", "text") != "text":
                raise StructuredOutputError("Structured decoding is unavailable for this service", backend=config.engine)
            if multimodal:
                if config.vision is not True:
                    raise ValueError("Vision capability is unavailable for this service")
                from .multimodal import ninfer_count_body
                ninfer_count_body(payload)
            if not config.token_count_method or multimodal:
                if count_only or "input_tokens" in payload:
                    raise ValueError("Exact input token counting is unavailable for this request")
                if payload["max_tokens"] > config.context_size:
                    raise ValueError("max_tokens exceeds the configured context")
                if prepared is not None:
                    prepared.append(payload)
                return {"model_id": model_id, "n_ctx": actual_ctx, "input_tokens": None,
                        "reserved_tokens": None, "available_output_tokens": None,
                        "token_counting": {"available": False, "method": None}}
            if actual_ctx is None:
                props = self._json(session, base, "/props")
                actual_ctx = props.get("default_generation_settings", {}).get("n_ctx")
                if type(actual_ctx) is not int or actual_ctx != config.context_size:
                    raise ValueError("Service did not confirm the configured context")
        engine_name = props.get("backend") or getattr(config, "engine", "unknown")
        if isinstance(config, StrataProfile):
            engine_name = "strata"
        payload, structured = prepare(payload, backend=engine_name,
            keywords=getattr(config, "structured_output_keywords", ()),
            binary_sha256=getattr(config, "binary_sha256", None))
        if prepared is not None:
            prepared.append(payload)
        template_body = {"messages": payload["messages"]}
        if "chat_template_kwargs" in payload:
            template_body["chat_template_kwargs"] = payload["chat_template_kwargs"]
        if "response_format" in payload:
            # Some engines render the schema into the actual generation prompt.
            template_body["response_format"] = payload["response_format"]
        reserve = 0
        if isinstance(config, StrataProfile):
            if multimodal:
                from .multimodal import ninfer_count_body
                ninfer_count_body(payload)  # validate bounded local image inputs
            count_body = {k: v for k, v in payload.items() if k != "input_tokens"}
            count_body["model"] = model_id
            counted = self._json(session, base, "/v1/chat/completions/count_tokens", count_body, timeout=backend.timeout_seconds)
            count, reserve = counted.get("input_tokens"), counted.get("reserved_tokens")
            if type(count) is not int or count < 0 or reserve != 8:
                raise ValueError("invalid Strata token count or context reserve")
            method = "Strata chat completions count_tokens"
        elif multimodal:
            from .multimodal import ninfer_count_body
            if props.get("backend") != "ninfer" or not props.get("modalities", {}).get("vision"):
                raise ValueError("Managed visual budget requires probed NInfer vision/count endpoint; use external Connection for unmeasured engines")
            body = ninfer_count_body(payload)
            body["model"] = model_id
            count = self._json(session, base, "/v1/responses/input_tokens", body)["input_tokens"]
            if type(count) is not int or count <= 0:
                raise ValueError("invalid multimodal token count")
            method = "NInfer responses/input_tokens (text + decoded media)"
        else:
            try:
                rendered = self._json(session, base, "/apply-template", template_body)
            except CapabilityError as exc:
                exc.detail.update(backend=engine_name, stage="template_rendering")
                # Preserve the original backend body and provide all matching schema
                # locations rather than inventing an exact path when ambiguous.
                message = json.dumps(exc.detail["body"], ensure_ascii=False)
                match = re.search(r"unsupported JSON schema keyword: ([A-Za-z$]+)", message)
                if match and structured:
                    keyword = match.group(1)
                    schema = payload["response_format"]["json_schema"]["schema"]
                    paths = [pointer((*path, keyword)) for path, node in walk(schema)
                             if isinstance(node, dict) and keyword in node]
                    exc.detail.update(keyword=keyword, schema_paths=paths,
                                      conversion_available=False)
                    if len(paths) == 1:
                        exc.detail["schema_path"] = paths[0]
                raise
            tokens = self._json(
                session, base, "/tokenize",
                {"content": rendered["prompt"], "add_special": True, "parse_special": True},
            )["tokens"]
            if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                raise ValueError("server returned an invalid token array")
            count = len(tokens)
            method = "apply-template + tokenize"
        if "input_tokens" in payload and payload["input_tokens"] != count:
            raise ValueError(f"input_tokens assertion mismatch: server counted {count}")
        available = max(0, actual_ctx - count - reserve)
        if fit_output and available:
            payload["max_tokens"] = min(payload["max_tokens"], available)
        if not count_only and payload["max_tokens"] > available:
            raise ValueError(
                f"context overflow: {count} input + {payload['max_tokens']} output + {reserve} reserved > actual n_ctx {actual_ctx}; no truncation"
            )
        info = {
            "model_id": model_id,
            "n_ctx": actual_ctx,
            "input_tokens": count,
            "reserved_tokens": reserve,
            "available_output_tokens": available,
            "token_counting": {"available": True, "method": method},
        }
        if structured:
            info["structured_output"] = structured
        return info

    def release_workflow(self, profile=None):
        with self.gpu:
            if self.lease_owner != "workflow":
                return False
            if profile is not None and (not self._instance or self._instance["profile"] != profile):
                return False
            self.release()
            return True

    def workflow_chat(self, profile, messages, settings):
        """A native Chat graph uses the same gate, instance and unknown-outcome policy."""
        from .backend import BackendError, _chat_response_from_choice
        from .multimodal import has_media
        config = self.engine.prepare(self.profiles[profile])
        body = {k: v for k, v in settings.items() if k in {
            "temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty",
            "repeat_penalty", "seed", "response_format", "structured_output_mode", "chat_template_kwargs"}}
        body["messages"] = messages
        maximum = body.get("max_tokens", -1)
        if type(maximum) is not int or (maximum != -1 and maximum <= 0):
            raise BackendError("Managed Chat max_tokens must be -1 (automatic) or a positive integer")
        automatic = maximum == -1
        body["max_tokens"] = min(WORKFLOW_DEFAULT_OUTPUT_TOKENS, config.context_size) if automatic else maximum
        external = not getattr(config, "managed", True)
        remote = external and config.resource_group == "remote"
        with (nullcontext() if remote else self.gpu):
            active = False
            submitted = False
            backend = None
            self._activity = (profile, "starting")
            try:
                if self.blocked and not remote:
                    raise RuntimeError("GPU lease quarantined")
                if external:
                    if not remote:
                        self.release()
                    backend = self.engine.external.backend(config)
                else:
                    backend, lease_owner = self._start_managed(profile, config, "workflow", "workflow")
                if settings.get("enable_thinking") is not None:
                    body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}),
                        "enable_thinking": bool(settings["enable_thinking"])}
                if not external:
                    self.engine.begin_request(lease_owner)
                    active = True
                self._activity = (profile, "busy")
                original_body = body
                prepared = []
                info = self.preflight(backend, body, multimodal=has_media(messages), prepared=prepared,
                                      config=config if external else None, fit_output=automatic)
                body = prepared[0]
                if external:
                    info.update(self.engine.snapshot(profile, None, config=config))
                else:
                    self._mark_resident()
                    info.update(self.engine.snapshot(profile, self._instance["identity"]))
                self.journal.meta("model", info)
                body.update(model=info["model_id"], stream=False)
                submitted = True
                r = backend._session.post(backend.server_url + "/v1/chat/completions", json=body,
                                          timeout=backend.timeout_seconds, allow_redirects=False)
                if not r.ok:
                    raise BackendError(f"Managed chat HTTP {r.status_code}: {r.text[:800]}")
                data = r.json()
                if not isinstance(data, dict) or not data.get("choices"):
                    raise BackendError("Invalid managed chat response")
                self._validate_response_model(config, data)
                validate_response(original_body, data, info.get("engine", "unknown"))
                return _chat_response_from_choice(data["choices"][0])
            except StructuredOutputError as exc:
                raise BackendError(str(exc)) from exc
            except (requests.RequestException, ServerStartupTimeout):
                if not external:
                    self.blocked = True
                raise
            except (ValueError, TypeError) as exc:
                if submitted and not external:
                    self.blocked = True
                raise BackendError(str(exc)) from exc
            finally:
                if isinstance(backend, ServerBackend):
                    backend._session.close()
                if not external:
                    if active and not self.blocked:
                        self.engine.end_request(lease_owner)
                    elif not active:
                        self._handle_start_failure(profile)
                    self.last_used = time.monotonic()
                self._activity = None

    @staticmethod
    def _validate_response_model(config, response):
        if isinstance(config, ServiceProfile) and response.get("model", config.model_alias) != config.model_alias:
            raise ValueError("Response model identity differs from the configured alias")

    def run(self, rid):
        remote = self.job_resource_group(rid) == "remote"
        with (nullcontext() if remote else self.gpu):
            with self.lock:
                record = self.journal.get(rid)
                terminal = OP_TERMINAL if record.get("operation") else TERMINAL
                if record["state"] in terminal:
                    return record
                if record["state"] != "queued" or rid not in self.payloads:
                    raise RuntimeError("request is not eligible for execution")
                owner, profile, payload = self.payloads.pop(rid)
                self.journal.update(rid, state="starting")
                if record.get("operation"):
                    self._active_operation = (rid, owner, profile, payload)
            if record.get("operation"):
                return self.run_operation(rid, owner, profile, payload, record)

            original_config = self.profiles[profile]
            external = not getattr(original_config, "managed", True)
            active = False
            verified = False
            backend = None
            self._activity = (profile, "starting")
            try:
                if self.blocked and not remote:
                    raise RuntimeError("GPU lease quarantined")
                config = self.engine.prepare(original_config)
                from .multimodal import has_media
                lazy_count = (isinstance(config, StrataProfile) and bool(record.get("count_only"))
                              and not has_media(payload["messages"]))
                if external:
                    if not remote:
                        self.release()
                    backend = self.engine.external.backend(config)
                    identity = None
                    pid = None
                else:
                    self.journal.update(rid, gpu_budget=gpu_budget())
                    backend, lease_owner = self._start_managed(
                        profile, config, "api:" + owner, owner, rid,
                        count_only=lazy_count,
                    )
                    identity = self._instance["identity"]
                    pid = identity.get("pid")
                if self.journal.get(rid)["cancel_requested"]:
                    raise CancelledBeforeInference()
                if not external:
                    self.engine.begin_request(lease_owner)
                    active = True
                self._activity = (profile, "busy")
                snapshot = (self.engine.snapshot(profile, identity, config=config) if external
                            else self.engine.snapshot(profile, identity))
                self.journal.update(rid, state="running", pid=pid, runtime=snapshot)

                def preflight(info):
                    nonlocal verified
                    if self.journal.get(rid)["cancel_requested"]:
                        raise CancelledBeforeInference()
                    if not external:
                        if not lazy_count:
                            self._mark_resident()
                        elif self._instance["phase"] != "resident":
                            self._instance = {**self._instance, "phase": "stopped"}
                    verified = True
                    info.update(snapshot)
                    self.journal.update(rid, model=info)
                    self.journal.meta("model", info)

                if record.get("count_only"):
                    info = self.preflight(backend, payload, multimodal=has_media(payload["messages"]),
                                          count_only=True, **({"config": config} if external else {}))
                    preflight(info)
                    return self.journal.update(rid, state="completed", result=info, model=info)
                response, info = self.infer(backend, payload, preflight, **({"config": config} if external else {}))
                # Raw response belongs only to the authenticated result endpoint,
                # never to logs, ComfyUI history or websocket messages.
                try:
                    raw = response.json()
                except ValueError:
                    raw = response.text
                if not response.ok:
                    if snapshot["engine"] == "strata" and isinstance(raw, dict) and isinstance(raw.get("error"), dict) and raw["error"].get("code") == "structured_output_failed":
                        return self.journal.update(rid, state="failed", model=info, error={"kind": "structured_output", "stage": "output_validation", "backend": "strata", "body": raw, "message": raw["error"].get("message")})
                    return self.journal.update(
                        rid,
                        state="failed",
                        model=info,
                        error={"kind": "backend_http", "status": response.status_code, "body": raw,
                               "stage": "inference", "backend": snapshot["engine"]},
                    )
                if not isinstance(raw, dict) or not raw.get("choices"):
                    return self.journal.update(
                        rid,
                        state="failed",
                        model=info,
                        error={"kind": "invalid_response", "body": raw},
                    )
                try:
                    self._validate_response_model(config, raw)
                    validate_response(payload, raw, snapshot["engine"])
                except StructuredOutputError as exc:
                    return self.journal.update(rid, state="failed", model=info,
                        response=raw, usage=raw.get("usage"), error=exc.detail,
                        finish_reason=[c.get("finish_reason") if isinstance(c, dict) else None
                                       for c in raw["choices"]])
                return self.journal.update(
                    rid,
                    state="completed",
                    model=info,
                    response=raw,
                    usage=raw.get("usage"),
                    finish_reason=[c.get("finish_reason") for c in raw["choices"]],
                )
            except CancelledBeforeInference:
                return self.journal.update(rid, state="cancelled", cancellation="before_inference")
            except ServerStartupTimeout as exc:
                self.blocked = True
                return self.journal.update(
                    rid,
                    state="result_unknown",
                    error={"kind": "startup_timeout", "message": str(exc), "lease_retained": True},
                )
            except (CapabilityError, StructuredOutputError) as exc:
                return self.journal.update(rid, state="failed", error=exc.detail)
            except requests.RequestException as exc:
                if not external:
                    self.blocked = True
                return self.journal.update(
                    rid,
                    state="result_unknown",
                    error={
                        "kind": type(exc).__name__,
                        "message": "Transport failed; not replayed" + ("" if external else "; GPU lease retained"),
                        "detail": str(exc),
                    },
                )
            except Exception as exc:
                if not external and not active:
                    self._handle_start_failure(profile)
                return self.journal.update(
                    rid, state="failed", error={"kind": type(exc).__name__, "message": str(exc)}
                )
            finally:
                if isinstance(backend, ServerBackend):
                    backend._session.close()
                if active and not self.blocked:
                    self.engine.end_request(lease_owner)
                    if not verified and self._instance and self._instance["phase"] == "loading":
                        self._instance = {**self._instance, "phase": "unknown"}
                if not external:
                    self.last_used = time.monotonic()
                self._activity = None


def gpu_budget():
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {
                "free_bytes": free,
                "total_bytes": total,
                "note": "Live free VRAM includes resident ComfyUI CUDA overhead; no automatic context expansion",
            }
    except Exception:
        pass
    return {
        "free_bytes": None,
        "note": "VRAM measurement unavailable; configured context is never expanded",
    }


SCHEDULER: Scheduler | None = None


class LlamaWorkbenchQueuedText:
    CATEGORY = "Llama Workbench / Backend"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"request_id": ("STRING", {})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def execute(self, request_id):
        if SCHEDULER is None:
            raise RuntimeError("Managed text API is not configured")
        result = SCHEDULER.run(request_id)
        return (canonical({"request_id": request_id, "state": result["state"]}),)


def authorize(request, allow_local_ui=False):
    """Reject browser-origin calls; token required off loopback, no proxy trust."""
    if request.headers.get("Origin") and not allow_local_ui:
        raise PermissionError("browser-origin lifecycle requests are disabled")
    if allow_local_ui and request.headers.get("Origin"):
        from urllib.parse import urlparse

        origin = urlparse(request.headers["Origin"])
        if origin.netloc != request.host or origin.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise PermissionError("untrusted lifecycle origin")
    token = os.environ.get("LWB_API_TOKEN", "")
    clients = json.loads(os.environ.get("LWB_API_TOKENS_JSON", "{}"))
    supplied = request.headers.get("Authorization", "")
    if clients:
        for owner, client_token in clients.items():
            if client_token and secrets.compare_digest(supplied, "Bearer " + client_token):
                return owner
        raise PermissionError("authentication required")
    if token:
        if not secrets.compare_digest(supplied, "Bearer " + token):
            raise PermissionError("authentication required")
        return hashlib.sha256(token.encode()).hexdigest()[:24]
    peer = request.transport.get_extra_info("peername") if request.transport else None
    try:
        local = bool(peer) and ipaddress.ip_address(peer[0]).is_loopback
    except ValueError:
        local = False
    if not local:
        raise PermissionError("loopback or bearer authentication required")
    return "local"


def management_token():
    token = os.environ.get("LWB_ADMIN_TOKEN", "")
    if token or os.name != "posix":
        return token
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    token_file = config / "comfyui-llama-workbench" / "admin-token"
    try:
        fd = os.open(token_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                return ""
            value = stream.read(513)
        if len(value) <= 512:
            token = value.decode("ascii").strip()
            if token and all(33 <= ord(character) <= 126 for character in token):
                return token
    except (OSError, UnicodeError):
        pass
    return ""


def authorize_management(request):
    if request.headers.get("Origin"):
        raise PermissionError("service management token required")
    token = management_token()
    supplied = request.headers.get("Authorization", "")
    if not token or not secrets.compare_digest(supplied.encode(), ("Bearer " + token).encode()):
        raise PermissionError("service management token required")
    return "management"


def interrupted_history(executor, prompt_id, extra_data):
    executor.success = False
    executor.history_result = {"outputs": {}, "meta": {}}
    executor.status_messages = []
    if hasattr(executor, "server"):
        executor.server.client_id = (extra_data or {}).get("client_id")
        executor.server.last_node_id = None
    message = {"prompt_id": prompt_id, "node_id": None, "node_type": None, "executed": []}
    if callable(getattr(executor, "add_message", None)):
        executor.add_message("execution_interrupted", message, broadcast=True)
    else:
        executor.status_messages.append(("execution_interrupted", message))


def guard_executor(scheduler, original):
    try:
        from comfy.model_management import InterruptProcessingException
    except ImportError:
        InterruptProcessingException = ()

    def guarded(executor, prompt, *args, **kwargs):
        rid = None
        jobs = [n for n in prompt.values() if n.get("class_type") == NODE]
        if len(jobs) == 1:
            rid = jobs[0].get("inputs", {}).get("request_id")
        try:
            if rid and len(prompt) == 1 and hasattr(scheduler, "job_resource_group"):
                if scheduler.job_resource_group(rid) == "remote":
                    return original(executor, prompt, *args, **kwargs)
            if hasattr(scheduler, "wait_for_gpu"):
                if not scheduler.wait_for_gpu(rid, args[0] if args else kwargs.get("prompt_id")):
                    interrupted_history(executor, args[0] if args else kwargs.get("prompt_id"),
                                        args[1] if len(args) > 1 else kwargs.get("extra_data", {}))
                    return None
                try:
                    scheduler.before_graph(prompt)
                    if not rid:
                        check_native_interrupt()
                    return original(executor, prompt, *args, **kwargs)
                finally:
                    scheduler.gpu.release()
            with scheduler.gpu:
                scheduler.before_graph(prompt)
                return original(executor, prompt, *args, **kwargs)
        except InterruptProcessingException:
            interrupted_history(executor, args[0] if args else kwargs.get("prompt_id"),
                                args[1] if len(args) > 1 else kwargs.get("extra_data", {}))
            return None
        except Exception:
            # A native prompt worker may not catch exceptions from execute.
            # Report a failed graph without killing the worker or leaking data.
            executor.success = False
            executor.history_result = {"outputs": {}}
            executor.status_messages = [
                (
                    "execution_error",
                    {
                        "prompt_id": args[0] if args else kwargs.get("prompt_id"),
                        "exception_message": "LWB guarded execution failed or GPU lease quarantined",
                        "exception_type": "GPUExecutionBlocked",
                    },
                )
            ]
            return None
        finally:
            if rid:
                try:
                    record = scheduler.journal.get(rid)
                    if record["state"] in {"queued", "waiting_for_gpu", "waiting_resource"}:
                        scheduler.payloads.pop(rid, None)
                        scheduler.journal.update(
                            rid, state="failed", error={"kind": "node_not_executed"}
                        )
                    elif record["state"] in {"starting", "running", "loading", "unloading"}:
                        if not hasattr(scheduler, "job_resource_group") or scheduler.job_resource_group(rid) != "remote":
                            scheduler.blocked = bool(scheduler.journal.meta("lease"))
                        scheduler.journal.update(
                            rid, state="result_unknown", error={"kind": "node_execution_lost"}
                        )
                except KeyError:
                    pass

    guarded._lwb_guard = True
    return guarded


def lifecycle_restriction_enabled():
    """Read only server configuration, with explicit boolean semantics."""
    name = "LWB_RESTRICT_LIFECYCLE"
    value = os.environ.get(name, "false").strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true/false, 1/0, yes/no, or on/off")


def create_lifecycle_middleware():
    """Capture server policy at installation, never from HTTP/workflow inputs."""
    from aiohttp import web

    restrict_lifecycle = lifecycle_restriction_enabled()

    @web.middleware
    async def protect_lifecycle(request, handler):
        if request.method == "POST" and request.path in {"/prompt", "/api/prompt"}:
            body = await request.json()
            prompt = body.get("prompt", {})
            sensitive_nodes = {"LlamaWorkbench_StartServer", "LlamaWorkbench_StopServer",
                               "LlamaWorkbench_ManagedProfile"}
            if isinstance(prompt, dict) and any(
                isinstance(n, dict) and n.get("class_type") == NODE for n in prompt.values()
            ):
                raise web.HTTPForbidden(
                    text="QueuedText is internal; submit through /lwb/v1/requests"
                )
            if (
                restrict_lifecycle
                and isinstance(prompt, dict)
                and any(
                    isinstance(n, dict) and n.get("class_type") in sensitive_nodes
                    for n in prompt.values()
                )
            ):
                try:
                    authorize(request, allow_local_ui=True)
                except PermissionError:
                    raise web.HTTPForbidden(
                        text="LWB lifecycle nodes require local or authenticated access"
                    )
                # Strict mode preserves the original local-only lifecycle policy.
                peer = request.transport.get_extra_info("peername") if request.transport else None
                local = bool(peer) and ipaddress.ip_address(peer[0]).is_loopback
                if not local:
                    raise web.HTTPForbidden(
                        text="Remote lifecycle nodes are disabled; use administrator profiles at /lwb/v1/requests"
                    )
        return await handler(request)

    return protect_lifecycle


def install():
    """Fail closed if the expected native-worker integration cannot be installed."""
    global SCHEDULER
    import asyncio
    import execution
    from server import PromptServer
    from aiohttp import web
    import folder_paths

    if getattr(execution.PromptExecutor.execute, "_lwb_guard", False):
        raise RuntimeError("LWB scheduler already installed; hot reload is unsafe")
    instance = PromptServer.instance
    original = execution.PromptExecutor.execute

    def installation_failed(executor, prompt, *args, **kwargs):
        executor.success = False
        executor.history_result = {"outputs": {}}
        executor.status_messages = [
            (
                "execution_error",
                {
                    "exception_type": "LWBInstallationFailed",
                    "exception_message": "LWB scheduler initialization failed; refusing uncoordinated GPU execution",
                },
            )
        ]

    execution.PromptExecutor.execute = installation_failed
    protect_lifecycle = create_lifecycle_middleware()
    state_dir = Path(
        os.environ.get("LWB_STATE_DIR", str(Path(folder_paths.get_user_directory()) / "lwb"))
    )
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    state_dir.chmod(0o700)
    from .nodes import _release_comfy_model_cache
    from .catalog import Catalog

    def release_models():
        if not _release_comfy_model_cache():
            raise RuntimeError(
                "ComfyUI model cache release failed; refusing to load a second GPU model"
            )

    SCHEDULER = Scheduler(
        Journal(state_dir / "requests.sqlite3"), load_profiles(), release_models=release_models
    )
    SCHEDULER.queue = instance.prompt_queue
    SCHEDULER.install_queue_fairness()
    SCHEDULER.catalog = Catalog(SCHEDULER)
    execution.PromptExecutor.execute = guard_executor(SCHEDULER, original)

    async def dispatch(request):
        try:
            owner = authorize(request)
            rid = request.match_info.get("request_id")
            if rid and rid.startswith("@"):
                raise KeyError(rid)
            if request.method == "GET":
                if rid:
                    return web.json_response(SCHEDULER.journal.get(rid, owner))
                return web.json_response(SCHEDULER.catalog.status())
            if rid:
                return web.json_response(SCHEDULER.cancel(owner, rid))
            body = await request.json()
            if not isinstance(body, dict) or set(body) - {"request_id", "profile", "payload"}:
                raise ValueError("supported submission fields: request_id, profile, payload")
            record = SCHEDULER.submit(
                owner, body["profile"], body["payload"], body.get("request_id")
            )
            return web.json_response(record, status=202)
        except PermissionError:
            raise web.HTTPForbidden(text="authentication required")
        except KeyError:
            raise web.HTTPNotFound(text="unknown request or missing required field")
        except StructuredOutputError as exc:
            return web.json_response({"error": exc.detail}, status=400)
        except (ValueError, TypeError) as exc:
            raise web.HTTPBadRequest(text=str(exc))

    async def count_tokens(request):
        try:
            owner = authorize(request)
            body = await request.json()
            if not isinstance(body, dict) or set(body) - {"request_id", "profile", "payload", "wait", "cancel", "config_fingerprint"}:
                raise ValueError("supported fields: request_id, profile, payload, wait, cancel, config_fingerprint")
            wait, cancel = body.get("wait", True), body.get("cancel", False)
            if type(wait) is not bool or type(cancel) is not bool or (cancel and not body.get("request_id")):
                raise ValueError("wait and cancel must be booleans; cancellation requires request_id")
            if not isinstance(body["payload"], dict):
                raise ValueError("payload must be an object")
            payload = body["payload"].copy()
            payload.setdefault("max_tokens", 1)
            record = SCHEDULER.submit(owner, body["profile"], payload, body.get("request_id"), count_only=True,
                                      cancel_before_enqueue=cancel, expected_fingerprint=body.get("config_fingerprint"))
            if not wait or cancel:
                return web.json_response(record, status=202)
            while record["state"] not in TERMINAL:
                await asyncio.sleep(0.25)
                record = SCHEDULER.journal.get(record["request_id"], owner)
            if record["state"] == "completed":
                return web.json_response(record["result"])
            return web.json_response(record, status=409 if record["state"] == "result_unknown" else 400)
        except PermissionError:
            raise web.HTTPForbidden(text="authentication required")
        except (ValueError, TypeError, KeyError) as exc:
            raise web.HTTPBadRequest(text=str(exc))

    async def reconcile(request):
        try:
            authorize(request)
        except PermissionError:
            raise web.HTTPForbidden(text="authentication required")
        # Never wait on the GPU mutex from the event loop.
        return web.json_response(await asyncio.to_thread(SCHEDULER.reconcile))

    async def discovery(request):
        try:
            try:
                authorize(request)
            except PermissionError:
                authorize_management(request)
            profile = request.match_info.get("profile_id")
            catalog = SCHEDULER.catalog
            payload = catalog.detail(profile) if profile is not None else {"profiles": catalog.profiles()}
            return web.json_response(payload)
        except PermissionError:
            raise web.HTTPForbidden(text="authentication required")
        except KeyError:
            raise web.HTTPNotFound(text="unknown profile")

    async def lifecycle(request):
        try:
            owner = authorize_management(request)
            operation_id = request.match_info.get("operation_id")
            if operation_id is not None:
                return web.json_response(SCHEDULER.operation(owner, operation_id))
            action = request.path.rsplit("/", 1)[-1]
            profile = request.match_info["profile_id"]
            body = await request.json() if request.can_read_body else {}
            fields = {"request_id", "wait"} | ({"mode"} if action == "unload" else set())
            if not isinstance(body, dict) or set(body) - fields:
                raise ValueError("Unsupported lifecycle fields")
            wait = body.get("wait", False)
            mode = body.get("mode", "when_idle") if action == "unload" else None
            if type(wait) is not bool or (action == "unload" and mode not in ("if_idle", "when_idle")):
                raise ValueError("wait must be boolean and unload mode must be if_idle or when_idle")
            result = SCHEDULER.submit_operation(owner, profile, action, body.get("request_id"), mode)
            if wait:
                deadline = time.monotonic() + 30
                while result["state"] not in OP_TERMINAL and time.monotonic() < deadline:
                    await asyncio.sleep(0.25)
                    result = SCHEDULER.operation(owner, result["operation_id"])
            status = 200 if result["state"] in OP_TERMINAL else 202
            return web.json_response(result, status=status, headers={
                "Location": f"/lwb/v1/operations/{result['operation_id']}",
            })
        except PermissionError:
            raise web.HTTPForbidden(text="service management token required")
        except KeyError:
            raise web.HTTPNotFound(text="unknown profile or operation")
        except LifecycleConflict as exc:
            raise web.HTTPConflict(text=str(exc))
        except (ValueError, TypeError) as exc:
            raise web.HTTPBadRequest(text=str(exc))

    instance.app.middlewares.append(protect_lifecycle)

    instance.routes.get("/lwb/v1/status")(dispatch)
    instance.routes.post("/lwb/v1/requests")(dispatch)
    instance.routes.post("/lwb/v1/count_tokens")(count_tokens)
    instance.routes.get("/lwb/v1/requests/{request_id}")(dispatch)
    instance.routes.post("/lwb/v1/requests/{request_id}/cancel")(dispatch)
    instance.routes.post("/lwb/v1/reconcile")(reconcile)
    instance.routes.get("/lwb/v1/profiles")(discovery)
    instance.routes.get("/lwb/v1/profiles/{profile_id}")(discovery)
    instance.routes.post("/lwb/v1/profiles/{profile_id}/load")(lifecycle)
    instance.routes.post("/lwb/v1/profiles/{profile_id}/unload")(lifecycle)
    instance.routes.get("/lwb/v1/operations/{operation_id}")(lifecycle)

    def idle():
        while True:
            time.sleep(1)
            try:
                SCHEDULER.idle_release()
            except Exception:
                # Fail closed if the owned process could not be stopped.
                SCHEDULER.blocked = True

    threading.Thread(target=idle, name="lwb-idle-release", daemon=True).start()

    def observe():
        while True:
            time.sleep(1)
            try:
                SCHEDULER.refresh_runtime()
            except Exception:
                logging.warning("[Llama Workbench] Runtime observation failed")

    threading.Thread(target=observe, name="lwb-observe-runtime", daemon=True).start()
    logging.info(
        "[Llama Workbench] /lwb/v1 routes registered; %d administrator profiles; GPU quarantined=%s",
        len(SCHEDULER.profiles),
        SCHEDULER.blocked,
    )
