"""Durable text jobs executed by the *native ComfyUI prompt worker*.

No HTTP handler loads a model. A job is one output node, so the native queue
provides FIFO arbitration with image graphs for the entire inference lifetime.
"""

from __future__ import annotations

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
import threading
import time
import uuid

import requests

from .structured import (StructuredOutputError, check_local_schema, prepare, validate_response, walk, pointer)
from .process import OWNED_SERVER, ServerLaunchConfig, ServerLaunchError, ServerStartupTimeout
from .engines import EngineManager, ExecutionGate, NInferProfile, container_dead, fingerprint, gpu_clear, GPUOccupied, gpu_occupants
from .strata import StrataProfile, strata_dead

NODE = "LlamaWorkbench_QueuedText"
TERMINAL = {"completed", "failed", "cancelled", "result_unknown"}


class CancelledBeforeInference(Exception):
    """Targeted cancellation observed before any generation submission."""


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
    from .process import _parse_extra_args

    for name, value in raw.items():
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


def process_identity(pid):
    try:
        # comm may contain spaces and parentheses.
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "start_ticks": stat[19], "boot_id": boot_id()}
    except (OSError, IndexError):
        return None


def definitely_dead(identity):
    if not identity:
        return False
    if identity.get("kind") == "strata":
        return strata_dead(identity)
    if identity.get("kind") == "docker":
        return container_dead(identity)
    boot = boot_id()
    if boot != "unknown" and identity.get("boot_id") != boot:
        return True
    if identity.get("pid") and identity.get("start_ticks"):
        now = process_identity(identity["pid"])
        return (
            now is not None
            and now != identity
            or (
                now is None
                and not Path(f"/proc/{identity['pid']}").exists()
                and Path("/proc/self/stat").exists()
            )
        )
    return False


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

    def create(self, request_id, owner, digest, compatible_digests=()):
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
                if record["state"] not in TERMINAL:
                    self.update(
                        rid,
                        state="result_unknown",
                        error={
                            "kind": "worker_restart",
                            "message": "Not replayed; original execution outcome is unknown",
                        },
                    )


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
        self.blocked = bool(journal.meta("lease"))
        journal.recover()
        self.reconcile()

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
                    self.lease_owner = None
                self.journal.meta("lease", None)
                self.blocked = False
                self.gpu.unpin()
            elif self.blocked:
                self.gpu.pin()
            return {"blocked": self.blocked, "lease": self.journal.meta("lease")}
        finally:
            self.gpu.release()

    def submit(self, owner, profile, payload, request_id=None, count_only=False):
        if profile not in self.profiles:
            raise ValueError("unknown administrator profile")
        validate_payload(payload, allow_media=isinstance(self.profiles[profile], (NInferProfile, StrataProfile)))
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
        with self.lock:
            record, created = self.journal.create(rid, owner, digest, (full_digest,))
            if not created:
                return record
            if self.blocked:
                return self.journal.update(rid, state="failed", error={"kind": "gpu_quarantined"})
            if self.queue is None:
                return self.journal.update(rid, state="failed", error={"kind": "queue_unavailable"})
            self.payloads[rid] = (owner, profile, json.loads(canonical(payload)))
            prompt = {"1": {"class_type": NODE, "inputs": {"request_id": rid}}}
            # Append after ALL currently pending native jobs, even explicit priorities.
            # One text job per queue item bounds a continuous text batch at one
            # once an image is waiting. Never monopolize the worker with a batch.
            with self.queue.mutex:
                priority = max([0] + [item[0] + 1 for item in self.queue.queue])
                self.journal.update(rid, state="queued", prompt_id="lwb-" + rid, profile=profile, count_only=count_only)
                try:
                    self.queue.put((priority, "lwb-" + rid, prompt, {}, ["1"], {}))
                except Exception:
                    self.payloads.pop(rid, None)
                    self.journal.update(
                        rid, state="result_unknown", error={"kind": "enqueue_uncertain"}
                    )
                    raise
            return self.journal.get(rid)

    def cancel(self, owner, rid):
        with self.lock:
            record = self.journal.get(rid, owner)
            if record["state"] in TERMINAL:
                return record
            # A dequeued node checks the journal before starting, closing the race.
            if record["state"] in {"accepted", "queued", "waiting_for_gpu"}:
                self.queue.delete_queue_item(lambda item: item[1] == "lwb-" + rid)
                self.payloads.pop(rid, None)
                return self.journal.update(
                    rid, state="cancelled", cancellation="queue", cancel_requested=True
                )
            mode = "wait_for_start" if record["state"] == "starting" else "drain_in_flight"
            return self.journal.update(rid, cancel_requested=True, cancellation=mode)

    def release(self):
        if self.blocked:
            raise RuntimeError(
                "GPU lease quarantined: reconcile the unknown request before any model load"
            )
        if self.lease_owner:
            try:
                self.engine.stop(lease_owner=self.lease_owner)
            except Exception:
                self.blocked = True
                raise
            self.lease_owner = None
            self.journal.meta("lease", None)
            self.gpu.unpin()

    def before_graph(self, prompt):
        if self.blocked:
            raise RuntimeError("GPU lease quarantined; no automatic replay or model load")
        # All other graphs, including hand-submitted image graphs, must release
        # the managed resident model before executing their first node.
        has_job = any(n.get("class_type") == NODE for n in prompt.values())
        if has_job and len(prompt) != 1:
            raise RuntimeError("Managed text jobs must be standalone queue items")
        if not has_job:
            self.release()
            if self.gpu.filename:
                # Old Connection remains usable for pure client graphs. It never
                # authorizes loading an image model beside an external occupant.
                client_nodes = {
                    "LlamaWorkbench_Connection", "LlamaWorkbench_Chat", "LlamaWorkbench_ChatSettings",
                    "LlamaWorkbench_ChatDisplay", "LlamaWorkbench_Prompt", "LlamaWorkbench_SkillLoader",
                    "LlamaWorkbench_ManagedProfile", "LlamaWorkbench_Seed", "LoadImage",
                }
                if any(n.get("class_type") not in client_nodes for n in prompt.values()):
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
        try:
            while True:
                if rid and self.journal.get(rid)["state"] in TERMINAL:
                    return False
                if self.blocked:
                    raise ServerLaunchError("GPU lease quarantined")
                if self.gpu.acquire(blocking=False):
                    try:
                        if self.gpu.filename and not self.lease_owner:
                            self.release_models()
                            gpu_clear()
                    except GPUOccupied as exc:
                        reason = str(exc)
                        self.gpu.release()
                    except BaseException:
                        self.gpu.release()
                        raise
                    else:
                        if rid:
                            with self.lock:
                                if self.journal.get(rid)["state"] in TERMINAL:
                                    self.gpu.release()
                                    return False
                                self.journal.update(rid, state="queued", gpu_wait=None)
                        return True
                else:
                    reason = "Shared GPU switch lock held by another process"
                elapsed = time.monotonic() - started
                self.gpu_wait = {"prompt_id": prompt_id, "reason": reason, "waiting_seconds": round(elapsed, 1),
                                 "occupants": gpu_occupants()}
                if rid:
                    with self.lock:
                        if self.journal.get(rid)["state"] in TERMINAL:
                            return False
                        self.journal.update(rid, state="waiting_for_gpu", gpu_wait=self.gpu_wait)
                if self.gpu_wait_seconds and elapsed >= self.gpu_wait_seconds:
                    if rid:
                        with self.lock:
                            if self.journal.get(rid)["state"] not in TERMINAL:
                                self.payloads.pop(rid, None)
                                self.journal.update(rid, state="failed", error={"kind": "gpu_wait_timeout", "message": reason})
                    raise ServerLaunchError("GPU wait timeout: " + reason)
                if not rid:
                    try:
                        from comfy.model_management import throw_exception_if_processing_interrupted
                    except ImportError:
                        pass
                    else:
                        throw_exception_if_processing_interrupted()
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
            if (
                not self.blocked
                and self.lease_owner
                and time.monotonic() - self.last_used >= self.idle_seconds
            ):
                self.release()
        finally:
            self.gpu.release()

    @staticmethod
    def _json(session, base, path, body=None, timeout=30):
        response = (
            session.get(base + path, timeout=timeout)
            if body is None
            else session.post(base + path, json=body, timeout=timeout)
        )
        if not response.ok:
            raise CapabilityError(path, response)
        return response.json()

    def infer(self, backend, payload, on_preflight=lambda info: None):
        prepared = []
        from .multimodal import has_media
        info = self.preflight(backend, payload, multimodal=has_media(payload["messages"]), prepared=prepared)
        on_preflight(info)
        body = {k: v for k, v in prepared[0].items() if k != "input_tokens"}
        body.update(model=info["model_id"], stream=False)
        # One submission, one endpoint, no compatibility retry under any error.
        response = backend._session.post(
            backend.server_url + "/v1/chat/completions", json=body,
            timeout=backend.timeout_seconds
        )
        return response, info

    def preflight(self, backend, payload, multimodal=False, prepared=None, count_only=False):
        session = backend._session  # trust_env=False, including SOCKS proxies
        base = backend.server_url
        models = self._json(session, base, "/v1/models")
        props = self._json(session, base, "/props")
        config = self.engine.config
        engine_name = props.get("backend") or getattr(config, "engine", "unknown")
        if isinstance(config, StrataProfile):
            engine_name = "strata"
        payload, structured = prepare(payload, backend=engine_name,
            keywords=getattr(config, "structured_output_keywords", ()),
            binary_sha256=getattr(config, "binary_sha256", None))
        if prepared is not None:
            prepared.append(payload)
        model_id = models["data"][0]["id"]
        actual_ctx = props.get("default_generation_settings", {}).get("n_ctx")
        if type(actual_ctx) is not int or actual_ctx <= 0:
            raise ValueError("server did not disclose actual n_ctx")
        if actual_ctx != backend.context_size:
            raise ValueError(
                f"actual n_ctx={actual_ctx} differs from requested {backend.context_size}; refusing fallback"
            )
        template_body = {"messages": payload["messages"]}
        if "chat_template_kwargs" in payload:
            template_body["chat_template_kwargs"] = payload["chat_template_kwargs"]
        if "response_format" in payload:
            # Some engines render the schema into the actual generation prompt.
            template_body["response_format"] = payload["response_format"]
        reserve = 0
        if isinstance(config, StrataProfile):
            if model_id != config.model_alias:
                raise ValueError("Strata model identity differs from configured model")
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
        if not count_only and count + payload["max_tokens"] + reserve > actual_ctx:
            raise ValueError(
                f"context overflow: {count} input + {payload['max_tokens']} output + {reserve} reserved > actual n_ctx {actual_ctx}; no truncation"
            )
        info = {
            "model_id": model_id,
            "n_ctx": actual_ctx,
            "input_tokens": count,
            "reserved_tokens": reserve,
            "available_output_tokens": max(0, actual_ctx - count - reserve),
            "token_counting": {"available": True, "method": method},
        }
        if structured:
            info["structured_output"] = structured
        return info

    def release_workflow(self):
        with self.gpu:
            if self.lease_owner != "workflow":
                return False
            self.release()
            return True

    def workflow_chat(self, profile, messages, settings):
        """A native Chat graph uses the same gate, instance and unknown-outcome policy."""
        from .backend import BackendError, _chat_response_from_choice
        from .multimodal import has_media
        config = self.engine.prepare(self.profiles[profile])
        with self.gpu:
            if self.blocked:
                raise RuntimeError("GPU lease quarantined")
            if self.lease_owner and (self.lease_owner != "workflow"
                                     or not self.engine.is_running_for(config)):
                self.release()
            if not self.engine.is_running_for(config):
                self.release_models()
            self.lease_owner = "workflow"
            self.gpu.pin()
            self.journal.meta("lease", {"owner": "workflow", "identity":
                self.engine.identity(process_identity, boot_id)
                if self.engine.is_running_for(config) else {"boot_id": boot_id()}})

            def identity(value):
                self.journal.meta("lease", {"owner": "workflow", "identity": value})

            active = False
            submitted = False
            try:
                backend = self.engine.start(config, wait_seconds=config.startup_timeout_seconds,
                    timeout_seconds=3600, lease_owner="workflow", retain_on_timeout=True,
                    validate_custom_options=True, on_identity=identity,
                    on_spawn=lambda pid: identity(process_identity(pid) or {"pid": pid, "boot_id": boot_id()}),
                    **({"gate_fd": self.gpu.file.fileno()} if isinstance(config, StrataProfile) else {}))
                identity(self.engine.identity(process_identity, boot_id))
                body = {k: v for k, v in settings.items() if k in {
                    "temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty",
                    "repeat_penalty", "seed", "response_format", "structured_output_mode", "chat_template_kwargs"}}
                body["messages"] = messages
                if type(body.get("max_tokens")) is not int or body["max_tokens"] <= 0:
                    raise ValueError("Managed Chat requires explicit positive max_tokens")
                if settings.get("enable_thinking") is not None:
                    body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}),
                        "enable_thinking": bool(settings["enable_thinking"])}
                self.engine.begin_request("workflow")
                active = True
                original_body = body
                prepared = []
                info = self.preflight(backend, body, multimodal=has_media(messages), prepared=prepared)
                body = prepared[0]
                info.update(self.engine.snapshot(profile, self.engine.identity(process_identity, boot_id)))
                self.journal.meta("model", info)
                body.update(model=info["model_id"], stream=False)
                submitted = True
                r = backend._session.post(backend.server_url + "/v1/chat/completions", json=body,
                                          timeout=backend.timeout_seconds)
                if not r.ok:
                    raise BackendError(f"Managed chat HTTP {r.status_code}: {r.text[:800]}")
                data = r.json()
                if not isinstance(data, dict) or not data.get("choices"):
                    raise BackendError("Invalid managed chat response")
                validate_response(original_body, data, info.get("engine", "unknown"))
                return _chat_response_from_choice(data["choices"][0])
            except StructuredOutputError as exc:
                raise BackendError(str(exc)) from exc
            except (requests.RequestException, ServerStartupTimeout):
                self.blocked = True
                raise
            except (ValueError, TypeError) as exc:
                if submitted:
                    self.blocked = True
                raise BackendError(str(exc)) from exc
            finally:
                if active and not self.blocked:
                    self.engine.end_request("workflow")
                elif not active and not self.blocked and self.engine.no_instance_created():
                    self.lease_owner = None
                    self.journal.meta("lease", None)
                    self.gpu.unpin()
                self.last_used = time.monotonic()

    def run(self, rid):
        with self.gpu:
            with self.lock:
                record = self.journal.get(rid)
                if record["state"] in TERMINAL:
                    return record
                if record["state"] != "queued" or rid not in self.payloads:
                    raise RuntimeError("request is not eligible for execution")
                owner, profile, payload = self.payloads.pop(rid)
                self.journal.update(rid, state="starting")
            lease_owner = "api:" + owner
            active = False
            try:
                if self.blocked:
                    raise RuntimeError("GPU lease quarantined")
                original_config = self.profiles[profile]
                config = self.engine.prepare(original_config)
                if self.lease_owner and (
                    self.lease_owner != lease_owner or not self.engine.is_running_for(config)
                ):
                    self.release()
                if not self.engine.is_running_for(config):
                    self.release_models()
                self.lease_owner = lease_owner
                self.gpu.pin()
                # Write BEFORE spawn: a crash in the spawn window is quarantined.
                prior_identity = (
                    self.engine.identity(process_identity, boot_id)
                    if self.engine.is_running_for(config)
                    else None
                )
                self.journal.meta(
                    "lease",
                    {
                        "owner": owner,
                        "request_id": rid,
                        "identity": prior_identity or {"boot_id": boot_id()},
                    },
                )

                def spawned(pid):
                    self.journal.update(rid, pid=pid)
                    self.journal.meta(
                        "lease",
                        {
                            "owner": owner,
                            "request_id": rid,
                            "identity": process_identity(pid) or {"pid": pid, "boot_id": boot_id()},
                        },
                    )

                def identified(identity):
                    self.journal.update(rid, instance=identity, pid=identity.get("pid"))
                    self.journal.meta("lease", {
                        "owner": owner, "request_id": rid, "identity": identity,
                    })

                budget = gpu_budget()
                self.journal.update(rid, gpu_budget=budget)
                from .multimodal import has_media
                backend = self.engine.start(
                    config,
                    wait_seconds=getattr(original_config, "startup_timeout_seconds", 600),
                    retain_on_timeout=True,
                    validate_custom_options=True,
                    timeout_seconds=3600,
                    lease_owner=lease_owner,
                    on_spawn=spawned,
                    on_identity=identified,
                    **({"gate_fd": self.gpu.file.fileno(), "count_only": bool(record.get("count_only")) and not has_media(payload["messages"])} if isinstance(config, StrataProfile) else {}),
                )
                pid = self.engine.status()["pid"]
                identity = self.engine.identity(process_identity, boot_id)
                self.journal.meta(
                    "lease",
                    {
                        "owner": owner,
                        "request_id": rid,
                        "identity": identity,
                    },
                )
                if self.journal.get(rid)["cancel_requested"]:
                    raise CancelledBeforeInference()
                self.engine.begin_request(lease_owner)
                active = True
                snapshot = self.engine.snapshot(profile, identity)
                self.journal.update(rid, state="running", pid=pid, runtime=snapshot)

                def preflight(info):
                    if self.journal.get(rid)["cancel_requested"]:
                        raise CancelledBeforeInference()
                    info.update(snapshot)
                    self.journal.update(rid, model=info)
                    self.journal.meta("model", info)

                if record.get("count_only"):
                    info = self.preflight(backend, payload, multimodal=has_media(payload["messages"]), count_only=True)
                    preflight(info)
                    return self.journal.update(rid, state="completed", result=info, model=info)
                response, info = self.infer(backend, payload, preflight)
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
                self.blocked = True
                return self.journal.update(
                    rid,
                    state="result_unknown",
                    error={
                        "kind": type(exc).__name__,
                        "message": "Transport failed; not replayed; GPU lease retained",
                        "detail": str(exc),
                    },
                )
            except Exception as exc:
                # Failures before HTTP generation have no uncertain inference.
                if not active and not self.blocked and self.engine.no_instance_created():
                    self.lease_owner = None
                    self.journal.meta("lease", None)
                    self.gpu.unpin()
                return self.journal.update(
                    rid, state="failed", error={"kind": type(exc).__name__, "message": str(exc)}
                )
            finally:
                if active and not self.blocked:
                    self.engine.end_request(lease_owner)
                self.last_used = time.monotonic()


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


def guard_executor(scheduler, original):
    def guarded(executor, prompt, *args, **kwargs):
        rid = None
        jobs = [n for n in prompt.values() if n.get("class_type") == NODE]
        if len(jobs) == 1:
            rid = jobs[0].get("inputs", {}).get("request_id")
        try:
            if hasattr(scheduler, "wait_for_gpu"):
                if not scheduler.wait_for_gpu(rid, args[0] if args else kwargs.get("prompt_id")):
                    executor.success = False
                    executor.history_result = {"outputs": {}}
                    executor.status_messages = [("execution_interrupted", {"prompt_id": args[0] if args else kwargs.get("prompt_id")})]
                    return None
                try:
                    scheduler.before_graph(prompt)
                    return original(executor, prompt, *args, **kwargs)
                finally:
                    scheduler.gpu.release()
            with scheduler.gpu:
                scheduler.before_graph(prompt)
                return original(executor, prompt, *args, **kwargs)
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
                    if record["state"] in {"queued", "waiting_for_gpu"}:
                        scheduler.payloads.pop(rid, None)
                        scheduler.journal.update(
                            rid, state="failed", error={"kind": "node_not_executed"}
                        )
                    elif record["state"] in {"starting", "running"}:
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
    execution.PromptExecutor.execute = guard_executor(SCHEDULER, original)

    async def dispatch(request):
        try:
            owner = authorize(request)
            rid = request.match_info.get("request_id")
            if request.method == "GET":
                if rid:
                    return web.json_response(SCHEDULER.journal.get(rid, owner))
                return web.json_response(
                    {
                        "profiles": list(SCHEDULER.profiles),
                        "profile_details": {name: {
                            "engine": getattr(config, "engine", "llama.cpp"),
                            "logical_context": config.context_size,
                            "reserved_tokens": 8 if isinstance(config, StrataProfile) else 0,
                            "structured_output": {"constrained_decoding": not isinstance(config, StrataProfile), "post_validate": True},
                            "vision": isinstance(config, (NInferProfile, StrataProfile)),
                            "token_counting": True,
                            "config_fingerprint": fingerprint(EngineManager.prepare(config)),
                            "measurement_source": "administrator_configuration",
                        } for name, config in SCHEDULER.profiles.items()},
                        "worker_pid": os.getpid(),
                        "model": SCHEDULER.journal.meta("model"),
                        "gpu": {"blocked": SCHEDULER.blocked, "waiting": SCHEDULER.gpu_wait},
                        "policy": {
                            "max_text_batch_when_images_wait": 1,
                            "idle_seconds": SCHEDULER.idle_seconds,
                            "cancel_running": "drain_in_flight",
                        },
                    }
                )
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
        import asyncio
        try:
            owner = authorize(request)
            body = await request.json()
            if not isinstance(body, dict) or set(body) - {"request_id", "profile", "payload"}:
                raise ValueError("supported fields: request_id, profile, payload")
            payload = dict(body["payload"])
            payload.setdefault("max_tokens", 1)
            record = SCHEDULER.submit(owner, body["profile"], payload, body.get("request_id"), count_only=True)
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
        import asyncio

        return web.json_response(await asyncio.to_thread(SCHEDULER.reconcile))

    instance.app.middlewares.append(protect_lifecycle)

    instance.routes.get("/lwb/v1/status")(dispatch)
    instance.routes.post("/lwb/v1/requests")(dispatch)
    instance.routes.post("/lwb/v1/count_tokens")(count_tokens)
    instance.routes.get("/lwb/v1/requests/{request_id}")(dispatch)
    instance.routes.post("/lwb/v1/requests/{request_id}/cancel")(dispatch)
    instance.routes.post("/lwb/v1/reconcile")(reconcile)

    def idle():
        while True:
            time.sleep(1)
            try:
                SCHEDULER.idle_release()
            except Exception:
                # Fail closed if the owned process could not be stopped.
                SCHEDULER.blocked = True

    threading.Thread(target=idle, name="lwb-idle-release", daemon=True).start()
    logging.info(
        "[Llama Workbench] /lwb/v1 routes registered; %d administrator profiles; GPU quarantined=%s",
        len(SCHEDULER.profiles),
        SCHEDULER.blocked,
    )
